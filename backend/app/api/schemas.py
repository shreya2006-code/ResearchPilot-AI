"""Pydantic request/response schemas for API endpoints."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.models import DocumentStatus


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


class DocumentIndexResponse(BaseModel):
    """Structured response returned after chunking and embedding a document."""

    document_id: uuid.UUID
    status: Literal["indexed"]
    chunk_count: int
    total_tokens: int
    embedding_model: str
    embedding_dimension: int
    reindexed: bool


class APIErrorResponse(BaseModel):
    """Safe, structured error response for document API endpoints."""

    detail: str
    error_code: str
    document_id: uuid.UUID | None = None
