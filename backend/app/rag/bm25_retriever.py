"""Thread-safe, version-checked BM25 keyword retriever for scientific document chunks."""

from __future__ import annotations

import logging
import math
import re
import threading
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from rank_bm25 import BM25Okapi
from sqlalchemy import String, cast, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.models import Document, DocumentChunk, DocumentStatus
from app.rag.retrieval_types import PageProvenance, RankedChunk, RetrievedChunk
from app.services.exceptions import InvalidQueryError, RetrievalError

logger = logging.getLogger(__name__)

_SCIENTIFIC_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_COMPOUND_SPLIT_RE = re.compile(r"[-_]+")


def tokenize_scientific_text(text: str) -> list[str]:
    """Tokenize scientific text while preserving identifiers, versions, and compounds.

    - Applies Unicode NFKC normalization (e.g. ligatures ``ﬁ`` -> ``fi``) and lowercasing.
    - Preserves versioned/technical identifiers such as ``bge-small-en-v1.5``, ``gpt-4``,
      ``resnet-50``, ``f1``, and ``l2``.
    - Expands hyphenated and underscored compounds into component tokens while retaining
      the original compound token.
    - Avoids aggressive stopword removal or stemming that can corrupt technical terms.
    """
    if not text:
        return []

    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    for match in _SCIENTIFIC_TOKEN_RE.finditer(normalized):
        token = match.group(0)
        tokens.append(token)
        if "-" in token or "_" in token:
            parts = [part for part in _COMPOUND_SPLIT_RE.split(token) if part]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class _LuceneBM25Okapi(BM25Okapi):
    """BM25Okapi preserving Okapi TF/length normalization with non-negative Lucene IDF.

    Standard ``rank_bm25.BM25Okapi`` can emit negative scores on tiny corpora (e.g.
    1-3 chunks) when a query term appears in >50% of chunks. Using Lucene's IDF
    ``ln(1 + (N - df + 0.5) / (df + 0.5))`` ensures exact matches always score
    strictly ``> 0.0`` while non-matches score ``0.0`` and rarer terms keep higher IDF.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        if not nd:
            self.average_idf = 0.0
            return
        idf_sum = 0.0
        for word, freq in nd.items():
            idf = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
            self.idf[word] = idf
            idf_sum += idf
        self.average_idf = idf_sum / len(self.idf)


@dataclass(frozen=True, slots=True)
class _CorpusFingerprint:
    """Aggregate signature of searchable chunks across ``completed`` documents.

    Limitation: this fingerprint reliably detects normal application lifecycle
    changes (initial indexing, force reindexing with new UUIDs/timestamps,
    document deletion, and document status changes). It is not guaranteed to
    detect arbitrary out-of-band in-place SQL ``UPDATE document_chunks SET content``
    edits that preserve exact chunk counts, IDs, timestamps, char counts, and
    token counts (since ``document_chunks`` has no ``updated_at`` column).
    """

    chunk_count: int
    distinct_document_count: int
    min_chunk_id: str | None
    max_chunk_id: str | None
    max_created_at: str | None
    sum_char_count: int
    sum_token_count: int


@dataclass(frozen=True, slots=True)
class _BM25CorpusSnapshot:
    """Immutable in-memory BM25 index snapshot (never caches embeddings or filenames)."""

    signature: _CorpusFingerprint
    chunk_ids: tuple[uuid.UUID, ...]
    document_ids: tuple[uuid.UUID, ...]
    bm25: _LuceneBM25Okapi | None


def _normalize_timestamp(value: datetime | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc).isoformat()
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


def _validate_search_inputs(
    query: str,
    top_k: int,
    document_ids: Sequence[uuid.UUID] | None,
) -> tuple[str, frozenset[uuid.UUID] | None]:
    if not isinstance(query, str) or not query.strip():
        raise InvalidQueryError("Search query must not be empty.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise InvalidQueryError("top_k must be an integer greater than or equal to 1.")

    allowed_doc_ids: frozenset[uuid.UUID] | None = None
    if document_ids is not None:
        if isinstance(document_ids, (str, bytes)):
            raise InvalidQueryError("document_ids must be a sequence of UUIDs.")
        collected: list[uuid.UUID] = []
        for doc_id in document_ids:
            if not isinstance(doc_id, uuid.UUID):
                raise InvalidQueryError("All document_ids must be valid UUID instances.")
            collected.append(doc_id)
        if not collected:
            raise InvalidQueryError("document_ids must not be an empty list.")
        allowed_doc_ids = frozenset(collected)

    return query.strip(), allowed_doc_ids


class BM25Retriever:
    """In-memory BM25Okapi retriever backed by PostgreSQL ``document_chunks``.

    Maintains a thread-safe immutable corpus snapshot synchronized with the
    database via an aggregate corpus fingerprint, and hydrates only the winning
    top-k candidates live from the database to preserve up-to-date filenames and
    exact page provenance.
    """

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if isinstance(k1, bool) or not math.isfinite(k1) or k1 <= 0.0:
            raise ValueError("k1 must be a finite positive number.")
        if isinstance(b, bool) or not math.isfinite(b) or not (0.0 <= b <= 1.0):
            raise ValueError("b must be a finite number in [0.0, 1.0].")

        self._k1 = float(k1)
        self._b = float(b)
        self._lock = threading.RLock()
        self._snapshot: _BM25CorpusSnapshot | None = None
        self._rebuild_count = 0

    @property
    def rebuild_count(self) -> int:
        """Number of times the BM25 corpus snapshot has been built (useful for metrics/tests)."""
        with self._lock:
            return self._rebuild_count

    def invalidate(self) -> None:
        """Explicitly discard the cached BM25 corpus snapshot."""
        with self._lock:
            self._snapshot = None

    def search(
        self,
        session: Session,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedChunk]:
        """Search indexed chunks of ``completed`` documents using BM25Okapi.

        Returns deterministically ordered ``RankedChunk`` results with contiguous
        1-based ranks, ``source="bm25"``, and full live page provenance.
        """
        cleaned_query, allowed_doc_ids = _validate_search_inputs(
            query,
            top_k,
            document_ids,
        )

        query_tokens = tokenize_scientific_text(cleaned_query)
        if not query_tokens:
            return []

        snapshot = self._get_or_refresh_snapshot(session)
        if snapshot.bm25 is None or not snapshot.chunk_ids:
            return []

        # Score completely outside the lock on the immutable snapshot.
        scored_candidates = self._score_snapshot(
            snapshot=snapshot,
            query_tokens=query_tokens,
            allowed_doc_ids=allowed_doc_ids,
            top_k=top_k,
        )
        if not scored_candidates:
            return []

        return self._hydrate_candidates(session, scored_candidates)

    def _get_or_refresh_snapshot(self, session: Session) -> _BM25CorpusSnapshot:
        current_signature = self._compute_fingerprint(session)

        with self._lock:
            if (
                self._snapshot is not None
                and self._snapshot.signature == current_signature
            ):
                return self._snapshot

            # Build the new snapshot completely before replacing self._snapshot
            # so any failure preserves the previous valid snapshot intact.
            new_snapshot = self._build_snapshot(session, current_signature)
            self._snapshot = new_snapshot
            self._rebuild_count += 1
            return new_snapshot

    def _compute_fingerprint(self, session: Session) -> _CorpusFingerprint:
        statement = (
            select(
                func.count(DocumentChunk.id),
                func.count(func.distinct(DocumentChunk.document_id)),
                func.min(cast(DocumentChunk.id, String)),
                func.max(cast(DocumentChunk.id, String)),
                func.max(DocumentChunk.created_at),
                func.coalesce(func.sum(DocumentChunk.char_count), 0),
                func.coalesce(func.sum(DocumentChunk.token_count), 0),
            )
            .select_from(DocumentChunk)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.COMPLETED)
        )
        try:
            row = session.execute(statement).one()
        except SQLAlchemyError as exc:
            logger.error("BM25 fingerprint query failed (%s).", type(exc).__name__)
            raise RetrievalError("Failed to verify BM25 search index state.") from exc

        return _CorpusFingerprint(
            chunk_count=int(row[0] or 0),
            distinct_document_count=int(row[1] or 0),
            min_chunk_id=str(row[2]) if row[2] is not None else None,
            max_chunk_id=str(row[3]) if row[3] is not None else None,
            max_created_at=_normalize_timestamp(row[4]),
            sum_char_count=int(row[5] or 0),
            sum_token_count=int(row[6] or 0),
        )

    def _build_snapshot(
        self,
        session: Session,
        signature: _CorpusFingerprint,
    ) -> _BM25CorpusSnapshot:
        if signature.chunk_count == 0:
            return _BM25CorpusSnapshot(
                signature=signature,
                chunk_ids=(),
                document_ids=(),
                bm25=None,
            )

        statement = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.content,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.COMPLETED)
            .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
        )
        try:
            rows = session.execute(statement).all()
        except SQLAlchemyError as exc:
            logger.error("BM25 corpus rebuild query failed (%s).", type(exc).__name__)
            raise RetrievalError("Failed to build BM25 search corpus.") from exc

        if not rows:
            return _BM25CorpusSnapshot(
                signature=signature,
                chunk_ids=(),
                document_ids=(),
                bm25=None,
            )

        chunk_ids = tuple(row[0] for row in rows)
        document_ids = tuple(row[1] for row in rows)
        tokenized_corpus = [tokenize_scientific_text(row[2]) for row in rows]

        if not any(tokenized_corpus):
            return _BM25CorpusSnapshot(
                signature=signature,
                chunk_ids=chunk_ids,
                document_ids=document_ids,
                bm25=None,
            )

        bm25 = _LuceneBM25Okapi(tokenized_corpus, k1=self._k1, b=self._b)
        return _BM25CorpusSnapshot(
            signature=signature,
            chunk_ids=chunk_ids,
            document_ids=document_ids,
            bm25=bm25,
        )

    @staticmethod
    def _score_snapshot(
        *,
        snapshot: _BM25CorpusSnapshot,
        query_tokens: list[str],
        allowed_doc_ids: frozenset[uuid.UUID] | None,
        top_k: int,
    ) -> list[tuple[uuid.UUID, float]]:
        assert snapshot.bm25 is not None
        candidates: list[tuple[uuid.UUID, float]] = []

        if allowed_doc_ids is not None:
            matching_indices = [
                idx
                for idx, doc_id in enumerate(snapshot.document_ids)
                if doc_id in allowed_doc_ids
            ]
            if not matching_indices:
                return []
            raw_scores = snapshot.bm25.get_batch_scores(query_tokens, matching_indices)
            for corpus_idx, raw_score in zip(matching_indices, raw_scores, strict=True):
                score = float(raw_score)
                if math.isfinite(score) and score > 0.0:
                    candidates.append((snapshot.chunk_ids[corpus_idx], score))
        else:
            raw_scores = snapshot.bm25.get_scores(query_tokens)
            for corpus_idx, raw_score in enumerate(raw_scores):
                score = float(raw_score)
                if math.isfinite(score) and score > 0.0:
                    candidates.append((snapshot.chunk_ids[corpus_idx], score))

        candidates.sort(key=lambda item: (-item[1], str(item[0])))
        return candidates[:top_k]

    def _hydrate_candidates(
        self,
        session: Session,
        scored_candidates: Sequence[tuple[uuid.UUID, float]],
    ) -> list[RankedChunk]:
        candidate_ids = [chunk_id for chunk_id, _ in scored_candidates]
        statement = (
            select(DocumentChunk, Document.original_filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .options(selectinload(DocumentChunk.page_spans))
            .where(
                DocumentChunk.id.in_(candidate_ids),
                Document.status == DocumentStatus.COMPLETED,
            )
        )
        try:
            rows = session.execute(statement).all()
        except SQLAlchemyError as exc:
            logger.error("BM25 candidate hydration failed (%s).", type(exc).__name__)
            raise RetrievalError("Failed to load BM25 retrieval results.") from exc

        hydrated_by_id: dict[uuid.UUID, RetrievedChunk] = {}
        for chunk_row, original_filename in rows:
            page_spans = tuple(
                PageProvenance(
                    document_page_id=span.document_page_id,
                    page_number=span.page_number,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )
                for span in sorted(
                    chunk_row.page_spans,
                    key=lambda item: item.page_number,
                )
            )
            hydrated_by_id[chunk_row.id] = RetrievedChunk(
                chunk_id=chunk_row.id,
                document_id=chunk_row.document_id,
                original_filename=original_filename,
                chunk_index=chunk_row.chunk_index,
                content=chunk_row.content,
                token_count=chunk_row.token_count,
                page_start=chunk_row.page_start,
                page_end=chunk_row.page_end,
                page_spans=page_spans,
            )

        ranked_results: list[RankedChunk] = []
        stale_detected = False
        for chunk_id, score in scored_candidates:
            hydrated_chunk = hydrated_by_id.get(chunk_id)
            if hydrated_chunk is None:
                stale_detected = True
                continue
            ranked_results.append(
                RankedChunk(
                    chunk=hydrated_chunk,
                    rank=len(ranked_results) + 1,
                    score=score,
                    source="bm25",
                )
            )

        if stale_detected:
            self.invalidate()

        return ranked_results
