"""Typed data-transfer objects (DTOs) for semantic, BM25, and hybrid retrieval."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Literal

RetrievalSource = Literal["semantic", "bm25"]
RetrievalMode = Literal["hybrid", "semantic", "bm25"]

_VALID_SOURCES = frozenset({"semantic", "bm25"})


@dataclass(frozen=True, slots=True)
class PageProvenance:
    """Exact character span within one source PDF page that contributed to a chunk."""

    document_page_id: uuid.UUID
    page_number: int
    char_start: int
    char_end: int

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("page_number must be at least 1.")
        if self.char_start < 0:
            raise ValueError("char_start must be non-negative.")
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be strictly greater than char_start.")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Hydrated chunk metadata and page provenance preserved across retrieval stages."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    original_filename: str
    chunk_index: int
    content: str
    token_count: int
    page_start: int
    page_end: int
    page_spans: tuple[PageProvenance, ...] = ()

    def __post_init__(self) -> None:
        if not self.original_filename or not self.original_filename.strip():
            raise ValueError("original_filename must be non-empty.")
        if self.chunk_index < 0:
            raise ValueError("chunk_index must be non-negative.")
        if not self.content:
            raise ValueError("content must be non-empty.")
        if self.token_count < 1:
            raise ValueError("token_count must be at least 1.")
        if self.page_start < 1:
            raise ValueError("page_start must be at least 1.")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be greater than or equal to page_start.")

        previous_page = 0
        for span in self.page_spans:
            if span.page_number < self.page_start or span.page_number > self.page_end:
                raise ValueError(
                    "Each page_span.page_number must fall within [page_start, page_end]."
                )
            if span.page_number < previous_page:
                raise ValueError("page_spans must be ordered by ascending page_number.")
            previous_page = span.page_number


@dataclass(frozen=True, slots=True)
class RankedChunk:
    """Single-retriever ranked candidate preserving original source, rank, and score."""

    chunk: RetrievedChunk
    rank: int
    score: float
    source: RetrievalSource

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must be an integer at least 1.")
        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
        ):
            raise ValueError("score must be a finite float.")
        if self.source not in _VALID_SOURCES:
            raise ValueError(
                f"source must be one of {sorted(_VALID_SOURCES)}, got {self.source!r}."
            )


@dataclass(frozen=True, slots=True)
class HybridSearchHit:
    """Fused search result preserving RRF, retriever, and optional rerank metadata."""

    chunk: RetrievedChunk
    rank: int
    rrf_score: float
    semantic_rank: int | None = None
    semantic_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must be an integer at least 1.")
        if (
            isinstance(self.rrf_score, bool)
            or not isinstance(self.rrf_score, (int, float))
            or not math.isfinite(self.rrf_score)
            or self.rrf_score < 0.0
        ):
            raise ValueError("rrf_score must be a finite non-negative float.")

        if (self.semantic_rank is None) != (self.semantic_score is None):
            raise ValueError(
                "semantic_rank and semantic_score must either both be set or both be None."
            )
        if (self.bm25_rank is None) != (self.bm25_score is None):
            raise ValueError(
                "bm25_rank and bm25_score must either both be set or both be None."
            )
        if (self.rerank_rank is None) != (self.rerank_score is None):
            raise ValueError(
                "rerank_rank and rerank_score must either both be set or both be None."
            )
        if self.semantic_rank is None and self.bm25_rank is None:
            raise ValueError(
                "HybridSearchHit must include at least one of semantic or bm25 rank/score."
            )

        if self.semantic_rank is not None and (
            isinstance(self.semantic_rank, bool)
            or not isinstance(self.semantic_rank, int)
            or self.semantic_rank < 1
        ):
            raise ValueError("semantic_rank must be an integer at least 1.")
        if self.semantic_score is not None and (
            isinstance(self.semantic_score, bool)
            or not isinstance(self.semantic_score, (int, float))
            or not math.isfinite(self.semantic_score)
        ):
            raise ValueError("semantic_score must be a finite float.")
        if self.bm25_rank is not None and (
            isinstance(self.bm25_rank, bool)
            or not isinstance(self.bm25_rank, int)
            or self.bm25_rank < 1
        ):
            raise ValueError("bm25_rank must be an integer at least 1.")
        if self.bm25_score is not None and (
            isinstance(self.bm25_score, bool)
            or not isinstance(self.bm25_score, (int, float))
            or not math.isfinite(self.bm25_score)
        ):
            raise ValueError("bm25_score must be a finite float.")
        if self.rerank_rank is not None and (
            isinstance(self.rerank_rank, bool)
            or not isinstance(self.rerank_rank, int)
            or self.rerank_rank < 1
        ):
            raise ValueError("rerank_rank must be an integer at least 1.")
        if self.rerank_score is not None and (
            isinstance(self.rerank_score, bool)
            or not isinstance(self.rerank_score, (int, float))
            or not math.isfinite(self.rerank_score)
        ):
            raise ValueError("rerank_score must be a finite float.")
