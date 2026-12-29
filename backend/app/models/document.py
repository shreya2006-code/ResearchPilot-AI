"""SQLAlchemy ORM models for ingested PDF documents and extracted pages."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Enum as SQLEnum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.models.types import UTCDateTime, utc_now

if TYPE_CHECKING:
    from app.models.chunk import DocumentChunk, DocumentChunkPage


class DocumentStatus(StrEnum):
    """Processing lifecycle states for an ingested document."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


def _default_char_count(context: Any) -> int:
    """Compute character count from extracted_text when char_count is omitted."""
    extracted_text = context.get_current_parameters().get("extracted_text")
    return len(extracted_text) if isinstance(extracted_text, str) else 0


class Document(Base):
    """Metadata and processing state for an ingested PDF document.

    PDF binaries are stored externally on disk/object storage and referenced by
    ``storage_path`` rather than stored as large blobs inside PostgreSQL.
    """

    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("file_size_bytes > 0", name="file_size_bytes_positive"),
        CheckConstraint("length(sha256_hash) = 64", name="sha256_hash_length"),
        CheckConstraint(
            "page_count IS NULL OR page_count >= 0",
            name="page_count_non_negative",
        ),
        Index("ix_documents_sha256_hash", "sha256_hash"),
        Index("ix_documents_status_created_at", "status", "created_at"),
        Index("ix_documents_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
    )
    storage_path: Mapped[str] = mapped_column(
        String(1024),
        nullable=False,
        unique=True,
    )
    content_type: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        default="application/pdf",
        server_default="application/pdf",
    )
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[DocumentStatus] = mapped_column(
        SQLEnum(
            DocumentStatus,
            name="document_status",
            native_enum=False,
            create_constraint=True,
            values_callable=lambda enum_cls: [member.value for member in enum_cls],
            validate_strings=True,
            length=32,
        ),
        nullable=False,
        default=DocumentStatus.PENDING,
        server_default=DocumentStatus.PENDING.value,
    )
    page_count: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
        default=None,
    )
    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        default=None,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
    )

    pages: Mapped[list[DocumentPage]] = relationship(
        "DocumentPage",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentPage.page_number",
    )
    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentChunk.chunk_index",
    )

    def __repr__(self) -> str:
        status_value = (
            self.status.value if isinstance(self.status, DocumentStatus) else self.status
        )
        return (
            f"<Document id={self.id!r} "
            f"original_filename={self.original_filename!r} "
            f"status={status_value!r}>"
        )


class DocumentPage(Base):
    """Extracted text content for a single 1-indexed page of a Document."""

    __tablename__ = "document_pages"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "page_number",
            name="uq_document_pages_document_id_page_number",
        ),
        CheckConstraint("page_number >= 1", name="page_number_positive"),
        CheckConstraint("char_count >= 0", name="char_count_non_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    extracted_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="",
        server_default="",
    )
    char_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=_default_char_count,
        server_default="0",
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="pages",
    )
    chunk_spans: Mapped[list[DocumentChunkPage]] = relationship(
        "DocumentChunkPage",
        back_populates="document_page",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentPage id={self.id!r} "
            f"document_id={self.document_id!r} "
            f"page_number={self.page_number!r}>"
        )
