"""Pydantic request/response schemas for API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.llm.types import AnswerStatus
from app.models import DocumentStatus
from app.rag.retrieval_types import RetrievalMode


IndexingStatus = Literal["skipped", "indexed", "failed"]


class DocumentUploadResponse(BaseModel):
    """Structured response returned after successful PDF upload and extraction."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    original_filename: str
    status: DocumentStatus
    page_count: int
    file_size_bytes: int
    content_type: str
    sha256_hash: str
    created_at: datetime
    is_indexed: bool = False
    indexing_status: IndexingStatus = "skipped"
    chunk_count: int = 0
    total_tokens: int = 0
    embedding_model: str | None = None
    indexing_error: str | None = None


class DocumentIndexResponse(BaseModel):
    """Structured response returned after chunking and embedding a document."""

    document_id: uuid.UUID
    status: Literal["indexed"]
    chunk_count: int
    total_tokens: int
    embedding_model: str
    embedding_dimension: int
    reindexed: bool


class DocumentDetailResponse(BaseModel):
    """Document metadata combined with indexing readiness and chunk summary."""

    id: uuid.UUID
    original_filename: str
    status: DocumentStatus
    page_count: int | None
    file_size_bytes: int
    content_type: str
    sha256_hash: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    is_indexed: bool
    chunk_count: int
    total_tokens: int
    embedding_model: str | None = None


class DocumentListResponse(BaseModel):
    """Paginated list of documents returned by GET /api/v1/documents."""

    items: list[DocumentDetailResponse]
    total: int
    limit: int
    offset: int


class DocumentDeleteResponse(BaseModel):
    """Structured confirmation returned by DELETE /api/v1/documents/{document_id}."""

    document_id: uuid.UUID
    original_filename: str
    status: Literal["deleted"] = "deleted"


class RetrievalSearchRequest(BaseModel):
    """Request payload for hybrid, semantic-only, or BM25-only chunk retrieval."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., description="Natural language or keyword search query.")
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of ranked chunks to return (defaults to server config).",
    )
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        description="Optional list of unique document UUIDs to scope the search.",
    )
    mode: RetrievalMode = Field(
        default="hybrid",
        description="Retrieval strategy: 'hybrid', 'semantic', or 'bm25'.",
    )
    rerank: bool | None = Field(
        default=None,
        description=(
            "Optional override to enable or disable cross-encoder reranking. "
            "Defaults to server configuration in hybrid mode (disabled by default) "
            "and disabled in semantic/bm25 modes."
        ),
    )

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be blank.")
        if len(cleaned) > 2000:
            raise ValueError("Search query must not exceed 2000 characters.")
        return cleaned

    @field_validator("top_k", mode="before")
    @classmethod
    def _reject_boolean_top_k(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("top_k must be a positive integer.")
        return value

    @field_validator("rerank", mode="before")
    @classmethod
    def _validate_strict_bool_rerank(cls, value: object) -> object:
        if value is not None and not isinstance(value, bool):
            raise ValueError("rerank must be a boolean or null.")
        return value

    @field_validator("document_ids")
    @classmethod
    def _validate_document_ids(
        cls,
        value: list[uuid.UUID] | None,
    ) -> list[uuid.UUID] | None:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("document_ids must not be an empty list.")
        if len(set(value)) != len(value):
            raise ValueError("document_ids must not contain duplicate UUIDs.")
        return value


class PageProvenanceResponse(BaseModel):
    """Exact source PDF page span contributing to a retrieved chunk."""

    document_page_id: uuid.UUID
    page_number: int
    char_start: int
    char_end: int


class RetrievalHitResponse(BaseModel):
    """A single ranked retrieval result with provenance and retriever scores."""

    rank: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    original_filename: str
    chunk_index: int
    content: str
    token_count: int
    page_start: int
    page_end: int
    page_spans: list[PageProvenanceResponse]
    rrf_score: float
    semantic_rank: int | None = None
    semantic_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None


class RetrievalSearchResponse(BaseModel):
    """Structured search response returned by POST /api/v1/retrieval/search."""

    query: str
    mode: RetrievalMode
    top_k: int
    total_results: int
    reranked: bool = Field(
        default=False,
        description=(
            "True only when cross-encoder reranking executed and scored at least "
            "one candidate chunk; False when reranking was disabled or no "
            "candidates matched."
        ),
    )
    rerank_model: str | None = Field(
        default=None,
        description=(
            "Identifier of the cross-encoder model used when reranked is True; "
            "null when reranked is False."
        ),
    )
    results: list[RetrievalHitResponse]


class APIErrorResponse(BaseModel):
    """Safe, structured error response for API endpoints."""

    detail: str
    error_code: str
    document_id: uuid.UUID | None = None


class QARequest(BaseModel):
    """Request payload for grounded scientific question answering."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., description="Scientific research question to answer.")
    document_ids: list[uuid.UUID] | None = Field(
        default=None,
        max_length=100,
        description="Optional list of up to 100 unique document UUIDs to scope retrieval.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of chunks to retrieve (defaults to server QA config).",
    )
    mode: RetrievalMode = Field(
        default="hybrid",
        description="Retrieval strategy: 'hybrid', 'semantic', or 'bm25'.",
    )
    rerank: bool | None = Field(
        default=None,
        description=(
            "Optional override to enable or disable cross-encoder reranking before "
            "context construction."
        ),
    )
    include_retrieved_chunks: bool = Field(
        default=False,
        description="When true, include full retrieved chunk metadata in the response.",
    )

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        if len(cleaned) > 2000:
            raise ValueError("Question must not exceed 2000 characters.")
        return cleaned

    @field_validator("top_k", mode="before")
    @classmethod
    def _reject_boolean_top_k(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("top_k must be a positive integer.")
        return value

    @field_validator("rerank", mode="before")
    @classmethod
    def _validate_strict_bool_rerank(cls, value: object) -> object:
        if value is not None and not isinstance(value, bool):
            raise ValueError("rerank must be a boolean or null.")
        return value

    @field_validator("include_retrieved_chunks", mode="before")
    @classmethod
    def _validate_strict_bool_include_chunks(cls, value: object) -> object:
        if not isinstance(value, bool):
            raise ValueError("include_retrieved_chunks must be a boolean.")
        return value

    @field_validator("document_ids")
    @classmethod
    def _validate_document_ids(
        cls,
        value: list[uuid.UUID] | None,
    ) -> list[uuid.UUID] | None:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("document_ids must not be an empty list.")
        if len(set(value)) != len(value):
            raise ValueError("document_ids must not contain duplicate UUIDs.")
        return value


class AnswerCitationResponse(BaseModel):
    """Verified page-level citation linking an answer claim to a retrieved chunk."""

    source_label: str
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    original_filename: str
    chunk_index: int
    page_start: int
    page_end: int
    page_numbers: list[int]
    page_spans: list[PageProvenanceResponse]
    quote: str | None = None


class TokenUsageResponse(BaseModel):
    """Token consumption reported by the LLM provider."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class QAResponse(BaseModel):
    """Structured grounded answer response returned by POST /api/v1/qa/ask."""

    question: str
    status: AnswerStatus
    answer: str
    citations: list[AnswerCitationResponse]
    retrieval_mode: RetrievalMode
    reranked: bool = False
    rerank_model: str | None = None
    context_chunk_count: int
    context_token_count: int
    llm_provider: str | None = None
    llm_model: str | None = None
    usage: TokenUsageResponse | None = None
    retrieved_chunks: list[RetrievalHitResponse] | None = None
