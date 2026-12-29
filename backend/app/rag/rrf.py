"""Pure, deterministic Reciprocal Rank Fusion (RRF) for hybrid retrieval."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence

from app.rag.retrieval_types import (
    HybridSearchHit,
    RankedChunk,
    RetrievalSource,
    RetrievedChunk,
)

DEFAULT_RRF_K = 60


def _validate_rrf_parameters(
    *,
    k: int,
    semantic_weight: float,
    bm25_weight: float,
    top_k: int | None,
) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be an integer greater than or equal to 1.")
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
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
    ):
        raise ValueError("top_k must be None or an integer greater than or equal to 1.")


def _deduplicate_ranked_list(
    results: Sequence[RankedChunk],
    *,
    expected_source: RetrievalSource,
) -> dict[uuid.UUID, RankedChunk]:
    """Validate and deduplicate a single retriever's ranked candidates by ``chunk_id``.

    If a ``chunk_id`` appears more than once within the same ranked list:
    - Raises ``ValueError`` if the ``RetrievedChunk`` metadata differs.
    - Otherwise keeps the entry with the best (lowest) 1-based rank, breaking
      equal-rank ties by higher original retrieval score so duplicate entries
      are never double-counted.
    """
    deduped: dict[uuid.UUID, RankedChunk] = {}
    for item in results:
        if item.source != expected_source:
            raise ValueError(
                f"Expected RankedChunk with source={expected_source!r}, "
                f"got {item.source!r}."
            )
        if isinstance(item.rank, bool) or not isinstance(item.rank, int) or item.rank < 1:
            raise ValueError("All RankedChunk ranks must be integers at least 1.")
        if (
            isinstance(item.score, bool)
            or not isinstance(item.score, (int, float))
            or not math.isfinite(item.score)
        ):
            raise ValueError("All RankedChunk scores must be finite numbers.")

        chunk_id = item.chunk.chunk_id
        existing = deduped.get(chunk_id)
        if existing is not None:
            if item.chunk != existing.chunk:
                raise ValueError(
                    f"Conflicting RetrievedChunk metadata for duplicate chunk_id "
                    f"'{chunk_id}' in {expected_source} results."
                )
            if item.rank < existing.rank or (
                item.rank == existing.rank and item.score > existing.score
            ):
                deduped[chunk_id] = item
        else:
            deduped[chunk_id] = item
    return deduped


def reciprocal_rank_fusion(
    semantic_results: Sequence[RankedChunk],
    bm25_results: Sequence[RankedChunk],
    *,
    k: int = DEFAULT_RRF_K,
    semantic_weight: float = 1.0,
    bm25_weight: float = 1.0,
    top_k: int | None = None,
) -> list[HybridSearchHit]:
    """Fuse semantic and BM25 ranked chunks using Reciprocal Rank Fusion (RRF).

    Formula for each unique ``chunk_id``:
        ``rrf_score = (semantic_weight / (k + semantic_rank)) + (bm25_weight / (k + bm25_rank))``
    where missing sources contribute ``0.0``.

    Deterministic sorting & tie-breaking order:
        1. Higher ``rrf_score`` first.
        2. Lower best single-retriever rank (``min(semantic_rank, bm25_rank)``).
        3. Chunks present in both retrievers preferred over single-retriever hits.
        4. Higher ``semantic_score`` first (when available).
        5. Higher ``bm25_score`` first (when available).
        6. Lexicographically ascending ``str(chunk_id)`` for total determinism.

    Input sequences are never mutated.
    """
    _validate_rrf_parameters(
        k=k,
        semantic_weight=semantic_weight,
        bm25_weight=bm25_weight,
        top_k=top_k,
    )

    semantic_by_id = _deduplicate_ranked_list(
        semantic_results,
        expected_source="semantic",
    )
    bm25_by_id = _deduplicate_ranked_list(
        bm25_results,
        expected_source="bm25",
    )

    all_chunk_ids = set(semantic_by_id) | set(bm25_by_id)
    if not all_chunk_ids:
        return []

    sem_w = float(semantic_weight)
    bm25_w = float(bm25_weight)

    scored_entries: list[
        tuple[
            tuple[float, int, int, float, float, str],
            RetrievedChunk,
            float,
            int | None,
            float | None,
            int | None,
            float | None,
        ]
    ] = []

    for chunk_id in all_chunk_ids:
        sem_hit = semantic_by_id.get(chunk_id)
        bm25_hit = bm25_by_id.get(chunk_id)

        if sem_hit is not None and bm25_hit is not None and sem_hit.chunk != bm25_hit.chunk:
            raise ValueError(
                f"Conflicting RetrievedChunk metadata for chunk_id '{chunk_id}' "
                f"across semantic and bm25 results."
            )

        chunk = sem_hit.chunk if sem_hit is not None else bm25_hit.chunk  # type: ignore[union-attr]
        sem_rank = sem_hit.rank if sem_hit is not None else None
        sem_score = sem_hit.score if sem_hit is not None else None
        bm25_rank = bm25_hit.rank if bm25_hit is not None else None
        bm25_score = bm25_hit.score if bm25_hit is not None else None

        rrf_score = 0.0
        if sem_rank is not None:
            rrf_score += sem_w / (k + sem_rank)
        if bm25_rank is not None:
            rrf_score += bm25_w / (k + bm25_rank)

        available_ranks = [r for r in (sem_rank, bm25_rank) if r is not None]
        best_rank = min(available_ranks)
        dual_source_priority = 0 if (sem_rank is not None and bm25_rank is not None) else 1

        sort_key = (
            -rrf_score,
            best_rank,
            dual_source_priority,
            -(sem_score if sem_score is not None else float("-inf")),
            -(bm25_score if bm25_score is not None else float("-inf")),
            str(chunk_id),
        )
        scored_entries.append(
            (sort_key, chunk, rrf_score, sem_rank, sem_score, bm25_rank, bm25_score)
        )

    scored_entries.sort(key=lambda entry: entry[0])
    if top_k is not None:
        scored_entries = scored_entries[:top_k]

    return [
        HybridSearchHit(
            chunk=chunk,
            rank=final_rank,
            rrf_score=rrf_score,
            semantic_rank=sem_rank,
            semantic_score=sem_score,
            bm25_rank=bm25_rank,
            bm25_score=bm25_score,
        )
        for final_rank, (
            _sort_key,
            chunk,
            rrf_score,
            sem_rank,
            sem_score,
            bm25_rank,
            bm25_score,
        ) in enumerate(scored_entries, start=1)
    ]
