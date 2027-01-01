"""Document listing, inspection, and safe deletion service."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from sqlalchemy import Select, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, DocumentStatus
from app.services.exceptions import (
    DocumentNotFoundError,
    DocumentPersistenceError,
)
from app.services.storage import PDFStorageService

logger = logging.getLogger(__name__)

DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 100


def _is_postgresql_session(session: Session) -> bool:
    bind = session.get_bind()
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) == "postgresql"


def _build_document_delete_lock_query(
    document_id: uuid.UUID,
    *,
    for_update: bool,
) -> Select[tuple[Document]]:
    """Build the parent-document query used before deleting a document."""
    statement = select(Document).where(Document.id == document_id)
    if for_update:
        statement = statement.with_for_update()
    return statement


class CacheInvalidatorProtocol(Protocol):
    """Minimal protocol satisfied by BM25Retriever for post-delete cache invalidation."""

    def invalidate(self) -> None:
        ...


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    """Immutable view of a document's metadata combined with aggregated indexing state."""

    id: uuid.UUID
    original_filename: str
    status: DocumentStatus
    page_count: int | None
    file_size_bytes: int
    content_type: str
    sha256_hash: str
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    is_indexed: bool
    chunk_count: int
    total_tokens: int
    embedding_model: str | None


@dataclass(frozen=True, slots=True)
class DocumentListResult:
    """Paginated list of documents with indexing metadata."""

    items: tuple[DocumentSummary, ...]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True, slots=True)
class DocumentDeleteResult:
    """Outcome of a completed document deletion."""

    document_id: uuid.UUID
    original_filename: str
    deleted: bool = True


def _build_single_document_chunk_stats_subquery(document_id: uuid.UUID):
    return (
        select(
            DocumentChunk.document_id.label("document_id"),
            func.count(DocumentChunk.id).label("chunk_count"),
            func.coalesce(func.sum(DocumentChunk.token_count), 0).label("total_tokens"),
            func.max(DocumentChunk.embedding_model).label("embedding_model"),
        )
        .where(DocumentChunk.document_id == document_id)
        .group_by(DocumentChunk.document_id)
        .subquery()
    )


def _to_document_summary(
    document: Document,
    chunk_count: int,
    total_tokens: int,
    embedding_model: str | None,
) -> DocumentSummary:
    resolved_chunk_count = int(chunk_count or 0)
    resolved_total_tokens = int(total_tokens or 0)
    is_indexed = (
        document.status is DocumentStatus.COMPLETED and resolved_chunk_count > 0
    )
    return DocumentSummary(
        id=document.id,
        original_filename=document.original_filename,
        status=document.status,
        page_count=document.page_count,
        file_size_bytes=document.file_size_bytes,
        content_type=document.content_type,
        sha256_hash=document.sha256_hash,
        error_message=document.error_message,
        created_at=document.created_at,
        updated_at=document.updated_at,
        is_indexed=is_indexed,
        chunk_count=resolved_chunk_count,
        total_tokens=resolved_total_tokens,
        embedding_model=embedding_model if resolved_chunk_count > 0 else None,
    )


class DocumentManagementService:
    """Handles paginated document listing, detail retrieval, and safe deletion."""

    def __init__(
        self,
        *,
        storage: PDFStorageService,
        bm25_retriever: CacheInvalidatorProtocol | None = None,
    ) -> None:
        self._storage = storage
        self._bm25_retriever = bm25_retriever

    def list_documents(
        self,
        session: Session,
        *,
        limit: int = DEFAULT_LIST_LIMIT,
        offset: int = 0,
    ) -> DocumentListResult:
        """Return a paginated, deterministically ordered list of documents with index metadata.

        Orders newest-first by ``created_at DESC, id ASC`` and joins aggregated
        ``document_chunks`` counts in a single SQL query (no N+1 queries).
        """
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not (1 <= limit <= MAX_LIST_LIMIT)
        ):
            raise ValueError(f"limit must be an integer between 1 and {MAX_LIST_LIMIT}.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be an integer >= 0.")

        try:
            total = int(session.scalar(select(func.count(Document.id))) or 0)
            if total == 0 or offset >= total:
                return DocumentListResult(
                    items=(),
                    total=total,
                    limit=limit,
                    offset=offset,
                )

            # Paginate documents first, then aggregate chunk stats ONLY for the
            # document IDs on this page (fixed 3 queries total, no full-table chunk scan).
            documents = session.scalars(
                select(Document)
                .order_by(Document.created_at.desc(), Document.id.asc())
                .limit(limit)
                .offset(offset)
            ).all()
            if not documents:
                return DocumentListResult(
                    items=(),
                    total=total,
                    limit=limit,
                    offset=offset,
                )

            page_doc_ids = [doc.id for doc in documents]
            stats_rows = session.execute(
                select(
                    DocumentChunk.document_id,
                    func.count(DocumentChunk.id),
                    func.coalesce(func.sum(DocumentChunk.token_count), 0),
                    func.max(DocumentChunk.embedding_model),
                )
                .where(DocumentChunk.document_id.in_(page_doc_ids))
                .group_by(DocumentChunk.document_id)
            ).all()
        except SQLAlchemyError as exc:
            logger.error("Failed to list documents (%s).", type(exc).__name__)
            raise DocumentPersistenceError("Failed to list documents.") from exc

        stats_by_doc_id: dict[uuid.UUID, tuple[int, int, str | None]] = {
            doc_id: (chunk_count, total_tokens, embedding_model)
            for doc_id, chunk_count, total_tokens, embedding_model in stats_rows
        }
        items = tuple(
            _to_document_summary(
                doc,
                *stats_by_doc_id.get(doc.id, (0, 0, None)),
            )
            for doc in documents
        )
        return DocumentListResult(
            items=items,
            total=total,
            limit=limit,
            offset=offset,
        )

    def get_document(
        self,
        session: Session,
        document_id: uuid.UUID,
    ) -> DocumentSummary:
        """Fetch metadata and aggregated indexing summary for one document."""
        try:
            chunk_stats = _build_single_document_chunk_stats_subquery(document_id)
            statement = (
                select(
                    Document,
                    func.coalesce(chunk_stats.c.chunk_count, 0).label("chunk_count"),
                    func.coalesce(chunk_stats.c.total_tokens, 0).label("total_tokens"),
                    chunk_stats.c.embedding_model.label("embedding_model"),
                )
                .outerjoin(chunk_stats, Document.id == chunk_stats.c.document_id)
                .where(Document.id == document_id)
            )
            row = session.execute(statement).one_or_none()
        except SQLAlchemyError as exc:
            logger.error("Failed to retrieve document details (%s).", type(exc).__name__)
            raise DocumentPersistenceError(
                "Failed to retrieve document details."
            ) from exc

        if row is None:
            raise DocumentNotFoundError(document_id)

        document, chunk_count, total_tokens, embedding_model = row
        return _to_document_summary(
            document,
            chunk_count,
            total_tokens,
            embedding_model,
        )

    def delete_document(
        self,
        session: Session,
        document_id: uuid.UUID,
    ) -> DocumentDeleteResult:
        """Delete a document and its cascaded DB records, then remove its PDF and invalidate BM25.

        Deletion ordering is strictly DB-first:
        1. Delete the ``Document`` record and commit (cascading ``document_pages``,
           ``document_chunks``, and ``document_chunk_pages``).
        2. Only if the DB commit succeeds, delete the physical PDF confined inside
           ``storage.upload_dir`` (already-missing files are handled safely).
        3. Invalidate the shared BM25 corpus cache so deleted chunks are never served.
        """
        try:
            lock_stmt = _build_document_delete_lock_query(
                document_id,
                for_update=_is_postgresql_session(session),
            )
            document = session.scalar(lock_stmt)
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error("Failed to look up document for deletion (%s).", type(exc).__name__)
            raise DocumentPersistenceError("Failed to delete the document.") from exc

        if document is None:
            raise DocumentNotFoundError(document_id)

        original_filename = document.original_filename
        stored_filename = document.stored_filename

        try:
            session.delete(document)
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error("Failed to delete document record (%s).", type(exc).__name__)
            raise DocumentPersistenceError("Failed to delete the document.") from exc

        # Physical file removal runs strictly AFTER successful DB commit.
        if stored_filename:
            candidate_path = self._storage.upload_dir / stored_filename
            try:
                self._storage.delete_file(candidate_path)
            except Exception as exc:
                logger.warning(
                    "Failed to delete stored PDF after document deletion (%s).",
                    type(exc).__name__,
                )

        if self._bm25_retriever is not None:
            try:
                self._bm25_retriever.invalidate()
            except Exception as exc:
                logger.warning(
                    "Failed to invalidate BM25 cache after document deletion (%s).",
                    type(exc).__name__,
                )

        return DocumentDeleteResult(
            document_id=document_id,
            original_filename=original_filename,
            deleted=True,
        )
