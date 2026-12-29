"""SQLAlchemy ORM models for token-aware document chunks, provenance, and pgvector embeddings."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base
from app.models.types import UTCDateTime, utc_now

if TYPE_CHECKING:
    from app.models.document import Document, DocumentPage

EMBEDDING_DIMENSION = 384


class DocumentChunk(Base):
    """A token-aware overlapping text chunk with 384-dim pgvector embedding."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_id_chunk_index",
        ),
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        CheckConstraint("token_count > 0", name="token_count_positive"),
        CheckConstraint("char_count > 0", name="char_count_positive"),
        CheckConstraint("page_start >= 1", name="page_start_positive"),
        CheckConstraint("page_end >= page_start", name="page_end_gte_page_start"),
        Index("ix_document_chunks_document_id_page_start", "document_id", "page_start"),
        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_where=text("embedding IS NOT NULL"),
        ),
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
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(
        Vector(EMBEDDING_DIMENSION),
        nullable=True,
        default=None,
    )
    embedding_model: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        default=None,
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime(),
        nullable=False,
        default=utc_now,
        server_default=func.now(),
    )

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="chunks",
    )
    page_spans: Mapped[list[DocumentChunkPage]] = relationship(
        "DocumentChunkPage",
        back_populates="chunk",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="DocumentChunkPage.page_number",
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentChunk id={self.id!r} "
            f"document_id={self.document_id!r} "
            f"chunk_index={self.chunk_index!r} "
            f"pages={self.page_start}-{self.page_end}>"
        )


class DocumentChunkPage(Base):
    """Exact per-page character span provenance linking a chunk to each source page."""

    __tablename__ = "document_chunk_pages"
    __table_args__ = (
        CheckConstraint("page_number >= 1", name="page_number_positive"),
        CheckConstraint("char_start >= 0", name="char_start_non_negative"),
        CheckConstraint("char_end > char_start", name="char_end_gt_char_start"),
        Index("ix_document_chunk_pages_document_page_id", "document_page_id"),
        Index("ix_document_chunk_pages_page_number", "page_number"),
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_page_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("document_pages.id", ondelete="CASCADE"),
        primary_key=True,
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)

    chunk: Mapped[DocumentChunk] = relationship(
        "DocumentChunk",
        back_populates="page_spans",
    )
    document_page: Mapped[DocumentPage] = relationship(
        "DocumentPage",
        back_populates="chunk_spans",
    )

    def __repr__(self) -> str:
        return (
            f"<DocumentChunkPage chunk_id={self.chunk_id!r} "
            f"page_number={self.page_number!r} "
            f"span=[{self.char_start}:{self.char_end}]>"
        )
