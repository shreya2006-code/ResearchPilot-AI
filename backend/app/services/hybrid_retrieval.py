"""Hybrid retrieval service combining pgvector semantic search, BM25, and RRF."""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy.orm import Session

from app.rag.reranker import RerankerProtocol, RerankingError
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
DEFAULT_RERANK_CANDIDATE_LIMIT = 20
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
    reranked: bool = False
    rerank_model: str | None = None


class HybridRetrievalService:
    """Orchestrates semantic retrieval, BM25 keyword retrieval, RRF fusion, and optional reranking.

    Runs both retrievers sequentially when using a single SQLAlchemy ``Session``
    (sessions are not thread-safe) and never silently degrades to another mode
    or unreranked baseline if a required retrieval or reranking stage fails.
    """

    def __init__(
        self,
        *,
        semantic_retriever: RetrieverProtocol,
        bm25_retriever: RetrieverProtocol,
        reranker: RerankerProtocol | None = None,
        rerank_enabled_by_default: bool = False,
        rerank_candidate_limit: int = DEFAULT_RERANK_CANDIDATE_LIMIT,
        default_top_k: int = 10,
        max_top_k: int = 50,
        candidate_multiplier: int = 3,
        max_candidate_k: int = MAX_CANDIDATE_K,
        rrf_k: int = DEFAULT_RRF_K,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        if not isinstance(rerank_enabled_by_default, bool):
            raise ValueError("rerank_enabled_by_default must be a boolean.")
        if rerank_enabled_by_default and reranker is None:
            raise ValueError(
                "reranker must be provided when rerank_enabled_by_default is True."
            )
        if (
            isinstance(rerank_candidate_limit, bool)
            or not isinstance(rerank_candidate_limit, int)
            or rerank_candidate_limit < 1
        ):
            raise ValueError("rerank_candidate_limit must be an integer >= 1.")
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
        self._reranker = reranker
        self._rerank_enabled_by_default = rerank_enabled_by_default
        self._rerank_candidate_limit = rerank_candidate_limit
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
        rerank: bool | None = None,
    ) -> HybridSearchResult:
        """Execute hybrid, semantic-only, or BM25-only retrieval with optional reranking."""
        cleaned_query = self._validate_query(query)
        effective_top_k = self._validate_top_k(top_k)
        validated_mode = self._validate_mode(mode)
        validated_doc_ids = self._validate_document_ids(document_ids)
        should_rerank = self._resolve_rerank(mode=validated_mode, rerank=rerank)

        effective_rerank_limit = min(
            self._rerank_candidate_limit,
            self._max_candidate_k,
        )
        if should_rerank:
            if effective_top_k > effective_rerank_limit:
                raise InvalidQueryError(
                    f"top_k ({effective_top_k}) must not exceed the configured "
                    f"reranker candidate limit ({effective_rerank_limit}) when reranking is enabled."
                )
            if self._reranker is None:
                raise RetrievalError(
                    "Cross-encoder reranking was requested, but no reranker is configured."
                )

        # When reranking is active, retrieve and fuse an expanded candidate pool
        # strictly bounded by min(rerank_candidate_limit, max_candidate_k) before
        # scoring with the cross-encoder and truncating to effective_top_k.
        rerank_pool_k = effective_rerank_limit if should_rerank else effective_top_k

        semantic_hits: list[RankedChunk] = []
        bm25_hits: list[RankedChunk] = []

        if validated_mode == "hybrid":
            candidate_k = min(
                max(effective_top_k * self._candidate_multiplier, rerank_pool_k),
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
                top_k=rerank_pool_k,
                document_ids=validated_doc_ids,
            )
        else:
            bm25_hits = self._bm25_retriever.search(
                session,
                cleaned_query,
                top_k=rerank_pool_k,
                document_ids=validated_doc_ids,
            )

        try:
            fused_hits = reciprocal_rank_fusion(
                semantic_hits,
                bm25_hits,
                k=self._rrf_k,
                semantic_weight=self._semantic_weight,
                bm25_weight=self._bm25_weight,
                top_k=rerank_pool_k,
            )
        except ValueError as exc:
            logger.error(
                "RRF fusion failed due to inconsistent retrieval inputs (%s).",
                type(exc).__name__,
            )
            raise RetrievalError(
                "Failed to combine retrieval results due to inconsistent chunk metadata."
            ) from exc

        final_hits = fused_hits
        reranked = False
        rerank_model: str | None = None

        if should_rerank and fused_hits:
            reranker = self._reranker
            if reranker is None:
                raise RetrievalError(
                    "Cross-encoder reranking was requested, but no reranker is configured."
                )
            try:
                final_hits = reranker.rerank(
                    cleaned_query,
                    fused_hits,
                    top_k=effective_top_k,
                )
            except RerankingError as exc:
                logger.error(
                    "Cross-encoder reranking failed (%s).",
                    type(exc).__name__,
                )
                raise RetrievalError(
                    "Failed to rerank retrieval candidates."
                ) from exc
            except Exception as exc:
                logger.error(
                    "Unexpected error during cross-encoder reranking (%s).",
                    type(exc).__name__,
                )
                raise RetrievalError(
                    "Failed to rerank retrieval candidates."
                ) from exc

            reranked = True
            rerank_model = reranker.model_name

        return HybridSearchResult(
            query=cleaned_query,
            mode=validated_mode,
            top_k=effective_top_k,
            total_results=len(final_hits),
            hits=tuple(final_hits),
            reranked=reranked,
            rerank_model=rerank_model,
        )

    def _resolve_rerank(
        self,
        *,
        mode: RetrievalMode,
        rerank: bool | None,
    ) -> bool:
        if rerank is None:
            return self._rerank_enabled_by_default if mode == "hybrid" else False
        if not isinstance(rerank, bool):
            raise InvalidQueryError("rerank must be a boolean or null.")
        return rerank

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
