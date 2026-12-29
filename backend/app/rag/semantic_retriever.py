"""Stateless PostgreSQL pgvector cosine-distance semantic retriever."""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence

from sqlalchemy import Select, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, defer, selectinload

from app.models import Document, DocumentChunk, DocumentStatus
from app.rag.embeddings import (
    EmbeddingGenerationError,
    EmbeddingProvider,
    validate_embedding_vectors,
)
from app.rag.retrieval_types import PageProvenance, RankedChunk, RetrievedChunk
from app.services.exceptions import InvalidQueryError, RetrievalError

logger = logging.getLogger(__name__)

MAX_HNSW_EF_SEARCH = 1000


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


def _is_unrecognized_guc_error(exc: SQLAlchemyError) -> bool:
    """Return True only when PostgreSQL rejects an unknown GUC configuration parameter."""
    orig = getattr(exc, "orig", None)
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    message = str(orig or exc).lower()
    if "unrecognized configuration parameter" in message:
        return True
    return sqlstate == "42704" and "hnsw.iterative_scan" in message


class SemanticRetriever:
    """PostgreSQL pgvector cosine-distance retriever backed by HNSW indexing.

    Stateless across requests. Uses approximate nearest-neighbor HNSW search
    (``vector_cosine_ops`` / ``<=>``) over ``document_chunks`` belonging to
    ``completed`` documents matching the active embedding model. Note that HNSW
    is an approximate nearest-neighbor index and does not guarantee exact top-k
    recall in all edge cases.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        *,
        hnsw_ef_search: int = 64,
        use_iterative_scan_for_filters: bool = True,
    ) -> None:
        if (
            isinstance(hnsw_ef_search, bool)
            or not isinstance(hnsw_ef_search, int)
            or hnsw_ef_search < 1
            or hnsw_ef_search > MAX_HNSW_EF_SEARCH
        ):
            raise ValueError(
                f"hnsw_ef_search must be an integer between 1 and {MAX_HNSW_EF_SEARCH}."
            )
        if not isinstance(use_iterative_scan_for_filters, bool):
            raise ValueError("use_iterative_scan_for_filters must be a boolean.")

        self._embedding_provider = embedding_provider
        self._hnsw_ef_search = hnsw_ef_search
        self._use_iterative_scan_for_filters = use_iterative_scan_for_filters

    @property
    def embedding_provider(self) -> EmbeddingProvider:
        return self._embedding_provider

    @property
    def hnsw_ef_search(self) -> int:
        return self._hnsw_ef_search

    def search(
        self,
        session: Session,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedChunk]:
        """Run semantic cosine-distance search and return ranked chunks with provenance."""
        cleaned_query, allowed_doc_ids = _validate_search_inputs(
            query,
            top_k,
            document_ids,
        )

        query_vector = self._embed_query(cleaned_query)

        try:
            self._configure_hnsw_session(
                session,
                top_k=top_k,
                has_document_filter=allowed_doc_ids is not None,
            )
            rows = self._execute_query(
                session,
                query_vector,
                top_k=top_k,
                allowed_doc_ids=allowed_doc_ids,
            )
        except RetrievalError:
            raise
        except SQLAlchemyError as exc:
            logger.error("Semantic retrieval query failed (%s).", type(exc).__name__)
            raise RetrievalError("Failed to execute semantic retrieval query.") from exc

        return self._build_ranked_results(rows, top_k=top_k)

    def build_query(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int,
        document_ids: frozenset[uuid.UUID] | None = None,
    ) -> Select[tuple[DocumentChunk, str, float]]:
        """Build the PostgreSQL pgvector cosine-distance query.

        - Filters by ``documents.status = 'completed'``, ``embedding IS NOT NULL``
          (matching the partial HNSW index predicate), and exact ``embedding_model``.
        - Defers ``DocumentChunk.embedding`` so raw vectors are not transferred back.
        - Eagerly loads ``DocumentChunk.page_spans`` via ``selectinload`` (no N+1).
        - Orders strictly by cosine distance ascending for HNSW index compatibility.
        """
        distance_expr = DocumentChunk.embedding.cosine_distance(query_vector).label(
            "cosine_distance"
        )
        statement = (
            select(DocumentChunk, Document.original_filename, distance_expr)
            .join(Document, Document.id == DocumentChunk.document_id)
            .options(
                defer(DocumentChunk.embedding),
                selectinload(DocumentChunk.page_spans),
            )
            .where(
                Document.status == DocumentStatus.COMPLETED,
                DocumentChunk.embedding.is_not(None),
                DocumentChunk.embedding_model == self._embedding_provider.model_name,
            )
        )
        if document_ids is not None:
            statement = statement.where(
                DocumentChunk.document_id.in_(sorted(document_ids))
            )

        return statement.order_by(distance_expr.asc()).limit(top_k)

    def _embed_query(self, query: str) -> list[float]:
        try:
            raw_vector = self._embedding_provider.embed_query(query)
            validated = validate_embedding_vectors(
                [raw_vector],
                expected_count=1,
                expected_dimension=self._embedding_provider.dimension,
            )
        except EmbeddingGenerationError as exc:
            logger.error("Semantic query embedding failed (%s).", type(exc).__name__)
            raise RetrievalError(
                "Failed to generate query embedding for semantic retrieval."
            ) from exc
        except Exception as exc:
            logger.error(
                "Unexpected query embedding failure (%s).",
                type(exc).__name__,
            )
            raise RetrievalError(
                "Failed to generate query embedding for semantic retrieval."
            ) from exc

        return validated[0]

    def _configure_hnsw_session(
        self,
        session: Session,
        *,
        top_k: int,
        has_document_filter: bool,
    ) -> None:
        bind = session.get_bind()
        if bind is None or bind.dialect.name != "postgresql":
            return

        effective_ef_search = min(
            max(self._hnsw_ef_search, top_k * 2),
            MAX_HNSW_EF_SEARCH,
        )
        session.execute(
            text("SELECT set_config('hnsw.ef_search', :ef_search, true)"),
            {"ef_search": str(effective_ef_search)},
        )

        iterative_mode = (
            "relaxed_order"
            if (has_document_filter and self._use_iterative_scan_for_filters)
            else "off"
        )
        try:
            with session.begin_nested():
                session.execute(
                    text("SELECT set_config('hnsw.iterative_scan', :mode, true)"),
                    {"mode": iterative_mode},
                )
        except SQLAlchemyError as exc:
            if _is_unrecognized_guc_error(exc):
                logger.debug(
                    "PostgreSQL pgvector instance does not support "
                    "hnsw.iterative_scan; continuing without iterative scan."
                )
            else:
                raise

    def _execute_query(
        self,
        session: Session,
        query_vector: list[float],
        *,
        top_k: int,
        allowed_doc_ids: frozenset[uuid.UUID] | None,
    ) -> list[tuple[DocumentChunk, str, float]]:
        statement = self.build_query(
            query_vector,
            top_k=top_k,
            document_ids=allowed_doc_ids,
        )
        rows = session.execute(statement).all()
        return [(row[0], row[1], row[2]) for row in rows]

    @staticmethod
    def _build_ranked_results(
        rows: Sequence[tuple[DocumentChunk, str, float]],
        *,
        top_k: int,
    ) -> list[RankedChunk]:
        scored_chunks: list[tuple[float, RetrievedChunk]] = []

        for chunk_row, original_filename, raw_distance in rows:
            if (
                raw_distance is None
                or isinstance(raw_distance, bool)
                or not isinstance(raw_distance, (int, float))
            ):
                raise RetrievalError(
                    "Semantic retrieval returned an invalid cosine distance."
                )

            distance = float(raw_distance)
            if not math.isfinite(distance):
                raise RetrievalError(
                    "Semantic retrieval returned a non-finite cosine distance."
                )

            similarity = 1.0 - distance
            if not math.isfinite(similarity):
                raise RetrievalError(
                    "Semantic retrieval produced a non-finite similarity score."
                )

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
            retrieved = RetrievedChunk(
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
            scored_chunks.append((similarity, retrieved))

        scored_chunks.sort(key=lambda item: (-item[0], str(item[1].chunk_id)))
        return [
            RankedChunk(
                chunk=chunk,
                rank=rank,
                score=similarity,
                source="semantic",
            )
            for rank, (similarity, chunk) in enumerate(scored_chunks[:top_k], start=1)
        ]
