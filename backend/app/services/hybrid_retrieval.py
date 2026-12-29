"""Hybrid retrieval service combining pgvector semantic search, BM25, and RRF."""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy.orm import Session

from app.rag.retrieval_types import (
    HybridSearchHit,
    RankedChunk,
    RetrievalMode,
)
from app.rag.rrf import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.services.exceptions import InvalidQueryError, RetrievalError

logger = logging.getLogger(__name__)

MAX_QUERY_LENGTH = 2000
MAX_CANDIDATE_K = 200
_VALID_MODES = frozenset({"hybrid", "semantic", "bm25"})


class RetrieverProtocol(Protocol):
    """Minimal retriever contract satisfied by SemanticRetriever and BM25Retriever."""

    def search(
        self,
        session: Session,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedChunk]:
        ...


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    """Immutable result container returned by HybridRetrievalService.search()."""

    query: str
    mode: RetrievalMode
    top_k: int
    total_results: int
    hits: tuple[HybridSearchHit, ...]


class HybridRetrievalService:
    """Orchestrates semantic retrieval, BM25 keyword retrieval, and RRF fusion.

    Runs both retrievers sequentially when using a single SQLAlchemy ``Session``
    (sessions are not thread-safe) and never silently degrades to another mode
    if a required retriever fails.
    """

    def __init__(
        self,
        *,
        semantic_retriever: RetrieverProtocol,
        bm25_retriever: RetrieverProtocol,
        default_top_k: int = 10,
        max_top_k: int = 50,
        candidate_multiplier: int = 3,
        max_candidate_k: int = MAX_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        if isinstance(default_top_k, bool) or not isinstance(default_top_k, int) or default_top_k < 1:
            raise ValueError("default_top_k must be an integer >= 1.")
        if isinstance(max_top_k, bool) or not isinstance(max_top_k, int) or max_top_k < default_top_k:
            raise ValueError("max_top_k must be an integer >= default_top_k.")
        if (
            isinstance(candidate_multiplier, bool)
            or not isinstance(candidate_multiplier, int)
            or candidate_multiplier < 1
        ):
            raise ValueError("candidate_multiplier must be an integer >= 1.")
        if (
            isinstance(max_candidate_k, bool)
            or not isinstance(max_candidate_k, int)
            or max_candidate_k < max_top_k
        ):
            raise ValueError("max_candidate_k must be an integer >= max_top_k.")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
            raise ValueError("rrf_k must be an integer >= 1.")
        if (
            isinstance(semantic_weight, bool)
            or not isinstance(semantic_weight, (int, float))
            or not math.isfinite(semantic_weight)
            or semantic_weight < 0.0
        ):
            raise ValueError("semantic_weight must be a finite non-negative number.")
        if (
            isinstance(bm25_weight, bool)
            or not isinstance(bm25_weight, (int, float))
            or not math.isfinite(bm25_weight)
            or bm25_weight < 0.0
        ):
            raise ValueError("bm25_weight must be a finite non-negative number.")
        if semantic_weight == 0.0 and bm25_weight == 0.0:
            raise ValueError(
                "At least one of semantic_weight or bm25_weight must be greater than 0."
            )

        self._semantic_retriever = semantic_retriever
        self._bm25_retriever = bm25_retriever
        self._default_top_k = default_top_k
        self._max_top_k = max_top_k
        self._candidate_multiplier = candidate_multiplier
        self._max_candidate_k = max_candidate_k
        self._rrf_k = rrf_k
        self._semantic_weight = float(semantic_weight)
        self._bm25_weight = float(bm25_weight)

    def search(
        self,
        session: Session,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
        mode: RetrievalMode = "hybrid",
    ) -> HybridSearchResult:
        """Execute hybrid, semantic-only, or BM25-only retrieval over indexed chunks."""
        cleaned_query = self._validate_query(query)
        effective_top_k = self._validate_top_k(top_k)
        validated_mode = self._validate_mode(mode)
        validated_doc_ids = self._validate_document_ids(document_ids)

        semantic_hits: list[RankedChunk] = []
        bm25_hits: list[RankedChunk] = []

        if validated_mode == "hybrid":
            candidate_k = min(
                effective_top_k * self._candidate_multiplier,
                self._max_candidate_k,
            )
            # Execute sequentially on the single SQLAlchemy Session.
            semantic_hits = self._semantic_retriever.search(
                session,
                cleaned_query,
                top_k=candidate_k,
                document_ids=validated_doc_ids,
            )
            bm25_hits = self._bm25_retriever.search(
                session,
                cleaned_query,
                top_k=candidate_k,
                document_ids=validated_doc_ids,
            )
        elif validated_mode == "semantic":
            semantic_hits = self._semantic_retriever.search(
                session,
                cleaned_query,
                top_k=effective_top_k,
                document_ids=validated_doc_ids,
            )
        else:
            bm25_hits = self._bm25_retriever.search(
                session,
                cleaned_query,
                top_k=effective_top_k,
                document_ids=validated_doc_ids,
            )

        try:
            fused_hits = reciprocal_rank_fusion(
                semantic_hits,
                bm25_hits,
                k=self._rrf_k,
                semantic_weight=self._semantic_weight,
                bm25_weight=self._bm25_weight,
                top_k=effective_top_k,
            )
        except ValueError as exc:
            logger.error(
                "RRF fusion failed due to inconsistent retrieval inputs (%s).",
                type(exc).__name__,
            )
            raise RetrievalError(
                "Failed to combine retrieval results due to inconsistent chunk metadata."
            ) from exc

        return HybridSearchResult(
            query=cleaned_query,
            mode=validated_mode,
            top_k=effective_top_k,
            total_results=len(fused_hits),
            hits=tuple(fused_hits),
        )

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str):
            raise InvalidQueryError("Search query must be a string.")
        cleaned = query.strip()
        if not cleaned:
            raise InvalidQueryError("Search query must not be empty.")
        if len(cleaned) > MAX_QUERY_LENGTH:
            raise InvalidQueryError(
                f"Search query exceeds maximum length of {MAX_QUERY_LENGTH} characters."
            )
        return cleaned

    def _validate_top_k(self, top_k: int | None) -> int:
        if top_k is None:
            return self._default_top_k
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise InvalidQueryError(
                "top_k must be an integer greater than or equal to 1."
            )
        if top_k > self._max_top_k:
            raise InvalidQueryError(
                f"top_k must not exceed the configured maximum of {self._max_top_k}."
            )
        return top_k

    @staticmethod
    def _validate_mode(mode: str) -> RetrievalMode:
        if not isinstance(mode, str) or mode not in _VALID_MODES:
            raise InvalidQueryError(
                "mode must be one of 'hybrid', 'semantic', or 'bm25'."
            )
        return mode  # type: ignore[return-value]

    @staticmethod
    def _validate_document_ids(
        document_ids: Sequence[uuid.UUID] | None,
    ) -> tuple[uuid.UUID, ...] | None:
        if document_ids is None:
            return None
        if isinstance(document_ids, (str, bytes)):
            raise InvalidQueryError("document_ids must be a sequence of UUIDs.")

        seen: set[uuid.UUID] = set()
        validated: list[uuid.UUID] = []
        for doc_id in document_ids:
            if not isinstance(doc_id, uuid.UUID):
                raise InvalidQueryError("All document_ids must be valid UUID instances.")
            if doc_id in seen:
                raise InvalidQueryError(
                    "document_ids must not contain duplicate UUIDs."
                )
            seen.add(doc_id)
            validated.append(doc_id)

        if not validated:
            raise InvalidQueryError("document_ids must not be an empty list.")
        return tuple(validated)
