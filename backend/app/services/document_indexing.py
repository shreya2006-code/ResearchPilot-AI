"""Transactional document chunking and pgvector embedding indexing service."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import Connection, Select, delete, func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import (
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.chunker import PageTextInput, TextChunk, TokenAwareChunker
from app.rag.embeddings import (
    EmbeddingGenerationError,
    EmbeddingProvider,
    validate_embedding_vectors,
)
from app.services.concurrency import DocumentLockManager
from app.services.exceptions import (
    DocumentIndexingError,
    DocumentNotFoundError,
    DocumentNotReadyError,
)

logger = logging.getLogger(__name__)

_CHUNK_UNIQUE_CONSTRAINT_NAME = "uq_document_chunks_document_id_chunk_index"


def _is_postgresql_session(session: Session) -> bool:
    bind = session.get_bind()
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) == "postgresql"


def _owns_session_transaction(session: Session) -> bool:
    """Return True only when no outer transaction or savepoint is active on ``session``."""
    if session.in_transaction() or session.in_nested_transaction():
        return False
    bind = session.get_bind()
    if isinstance(bind, Connection) and bind.in_transaction():
        return False
    return True


def _build_document_lock_query(
    document_id: uuid.UUID,
    *,
    for_update: bool,
) -> Select[tuple[Document]]:
    """Build the parent-document query used in Phase 3 write locking.

    Uses ``populate_existing=True`` so an already-loaded ``Document`` in an
    externally managed session's identity map is refreshed from live DB state
    rather than reusing stale cached attributes.
    """
    statement = (
        select(Document)
        .where(Document.id == document_id)
        .execution_options(populate_existing=True)
    )
    if for_update:
        statement = statement.with_for_update()
    return statement


def _is_chunk_unique_violation(exc: IntegrityError) -> bool:
    """Return True ONLY when ``exc`` represents the chunk (document_id, chunk_index) unique constraint."""
    orig = getattr(exc, "orig", None)
    sqlstate = getattr(orig, "sqlstate", None) or getattr(orig, "pgcode", None)
    if sqlstate == "23505":
        diag = getattr(orig, "diag", None)
        constraint_name = getattr(diag, "constraint_name", None)
        if constraint_name is not None:
            return constraint_name == _CHUNK_UNIQUE_CONSTRAINT_NAME
        return _CHUNK_UNIQUE_CONSTRAINT_NAME in str(orig or exc).lower()

    message = str(orig or exc).lower()
    return (
        _CHUNK_UNIQUE_CONSTRAINT_NAME in message
        or "unique constraint failed: document_chunks.document_id, document_chunks.chunk_index"
        in message
    )


@dataclass(frozen=True, slots=True)
class DocumentIndexingResult:
    """Summary of a completed document chunking and embedding indexing operation."""

    document_id: uuid.UUID
    chunk_count: int
    total_tokens: int
    embedding_model: str
    embedding_dimension: int
    reindexed: bool


class DocumentIndexingService:
    """Chunks extracted document pages, generates embeddings, and stores them atomically."""

    def __init__(
        self,
        *,
        chunker: TokenAwareChunker,
        embedding_provider: EmbeddingProvider,
        lock_manager: DocumentLockManager | None = None,
    ) -> None:
        self._chunker = chunker
        self._embedding_provider = embedding_provider
        self._lock_manager = (
            lock_manager if lock_manager is not None else DocumentLockManager()
        )

    def index_document(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        force_reindex: bool = False,
    ) -> DocumentIndexingResult:
        """Index a completed document into ``document_chunks`` and ``document_chunk_pages``.

        Concurrency and transaction guarantees:
        - Acquires a per-document in-process lock via ``DocumentLockManager`` so
          same-process concurrent indexing of the same ``document_id`` avoids
          duplicate CPU work without blocking unrelated documents.
        - Splits execution into Phase 1 (unlocked read), Phase 2 (CPU chunking
          and embedding with zero DB row locks held), and Phase 3 (short locked
          write using PostgreSQL ``SELECT ... FOR UPDATE`` on ``documents(id)``).
        - Preserves externally managed transactions/savepoints by using a nested
          savepoint instead of top-level commit/rollback when the caller already
          owns an active transaction.
        """
        with self._lock_manager.acquire(document_id):
            return self._index_document_locked(
                session,
                document_id,
                force_reindex=force_reindex,
            )

    def _index_document_locked(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        force_reindex: bool,
    ) -> DocumentIndexingResult:
        owns_transaction = _owns_session_transaction(session)

        # --- Phase 1: Unlocked pre-flight read ---
        try:
            document = session.get(Document, document_id)
            if document is None:
                self._release_owned_read_transaction(session, owns_transaction)
                raise DocumentNotFoundError(document_id)

            if document.status is not DocumentStatus.COMPLETED:
                status_value = document.status.value
                self._release_owned_read_transaction(session, owns_transaction)
                raise DocumentNotReadyError(
                    document_id,
                    f"Document must have status 'completed' before indexing "
                    f"(current status: '{status_value}').",
                )

            if not force_reindex:
                existing_summary = self._get_existing_index_summary(session, document_id)
                if existing_summary is not None:
                    result = self._result_from_summary(document_id, existing_summary)
                    self._release_owned_read_transaction(session, owns_transaction)
                    return result

            pages = session.scalars(
                select(DocumentPage)
                .where(DocumentPage.document_id == document_id)
                .order_by(DocumentPage.page_number.asc())
            ).all()
            page_inputs = [
                PageTextInput(
                    document_page_id=page.id,
                    page_number=page.page_number,
                    text=page.extracted_text,
                )
                for page in pages
            ]
        except (DocumentNotFoundError, DocumentNotReadyError):
            raise
        except SQLAlchemyError as exc:
            self._release_owned_read_transaction(session, owns_transaction)
            logger.error(
                "Database read failed before indexing (%s).",
                type(exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to load document pages for indexing."
            ) from exc

        # End our own read-only transaction before slow CPU inference so we never
        # hold an IDLE IN TRANSACTION snapshot; never touch caller-owned transactions.
        self._release_owned_read_transaction(session, owns_transaction)

        if not page_inputs:
            raise DocumentNotReadyError(
                document_id,
                "Document has no extracted pages available for indexing.",
            )

        # --- Phase 2: Pure CPU chunking and embedding (ZERO DB locks held) ---
        text_chunks = self._chunker.chunk_pages(page_inputs)
        if not text_chunks:
            raise DocumentNotReadyError(
                document_id,
                "Document pages contain no indexable text.",
            )

        try:
            raw_vectors = self._embedding_provider.embed_texts(
                [chunk.content for chunk in text_chunks]
            )
            vectors = validate_embedding_vectors(
                raw_vectors,
                expected_count=len(text_chunks),
                expected_dimension=self._embedding_provider.dimension,
            )
        except EmbeddingGenerationError as exc:
            logger.error(
                "Embedding generation failed during indexing (%s).",
                type(exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to generate embeddings for document chunks."
            ) from exc

        # --- Phase 3: Short atomic locked write ---
        if owns_transaction:
            return self._persist_owned_transaction(
                session,
                document_id,
                text_chunks=text_chunks,
                vectors=vectors,
                force_reindex=force_reindex,
            )

        return self._persist_within_external_transaction(
            session,
            document_id,
            text_chunks=text_chunks,
            vectors=vectors,
            force_reindex=force_reindex,
        )

    def _persist_owned_transaction(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        text_chunks: list[TextChunk],
        vectors: list[list[float]],
        force_reindex: bool,
    ) -> DocumentIndexingResult:
        try:
            result, wrote_changes = self._write_chunks_locked(
                session,
                document_id,
                text_chunks=text_chunks,
                vectors=vectors,
                force_reindex=force_reindex,
            )
            if wrote_changes:
                session.commit()
            else:
                self._release_owned_read_transaction(session, True)
            return result
        except (DocumentNotFoundError, DocumentNotReadyError):
            self._release_owned_read_transaction(session, True)
            raise
        except IntegrityError as exc:
            session.rollback()
            return self._recover_from_integrity_error(
                session,
                document_id,
                exc=exc,
                force_reindex=force_reindex,
                owns_transaction=True,
            )
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Database persistence failed during indexing (%s).",
                type(exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to persist indexed document chunks."
            ) from exc

    def _persist_within_external_transaction(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        text_chunks: list[TextChunk],
        vectors: list[list[float]],
        force_reindex: bool,
    ) -> DocumentIndexingResult:
        """Persist inside a nested SAVEPOINT so caller-owned outer transactions stay intact."""
        try:
            with session.begin_nested():
                result, wrote_changes = self._write_chunks_locked(
                    session,
                    document_id,
                    text_chunks=text_chunks,
                    vectors=vectors,
                    force_reindex=force_reindex,
                )
                if wrote_changes:
                    session.flush()
            return result
        except (DocumentNotFoundError, DocumentNotReadyError):
            raise
        except IntegrityError as exc:
            # Savepoint automatically rolled back; outer transaction remains usable.
            return self._recover_from_integrity_error(
                session,
                document_id,
                exc=exc,
                force_reindex=force_reindex,
                owns_transaction=False,
            )
        except SQLAlchemyError as exc:
            logger.error(
                "Database persistence failed during indexing (%s).",
                type(exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to persist indexed document chunks."
            ) from exc

    def _write_chunks_locked(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        text_chunks: list[TextChunk],
        vectors: list[list[float]],
        force_reindex: bool,
    ) -> tuple[DocumentIndexingResult, bool]:
        """Acquire parent-row lock (PG FOR UPDATE), re-verify state, and stage chunk writes."""
        lock_stmt = _build_document_lock_query(
            document_id,
            for_update=_is_postgresql_session(session),
        )
        locked_document = session.scalar(lock_stmt)
        if locked_document is None:
            raise DocumentNotFoundError(document_id)

        if locked_document.status is not DocumentStatus.COMPLETED:
            raise DocumentNotReadyError(
                document_id,
                f"Document must have status 'completed' before indexing "
                f"(current status: '{locked_document.status.value}').",
            )

        locked_summary = self._get_existing_index_summary(session, document_id)
        if locked_summary is not None and not force_reindex:
            return self._result_from_summary(document_id, locked_summary), False

        chunk_models = self._build_chunk_models(
            document_id,
            text_chunks=text_chunks,
            vectors=vectors,
        )
        reindexed = locked_summary is not None
        if reindexed:
            session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            session.flush()
        session.add_all(chunk_models)

        return (
            DocumentIndexingResult(
                document_id=document_id,
                chunk_count=len(chunk_models),
                total_tokens=sum(chunk.token_count for chunk in text_chunks),
                embedding_model=self._embedding_provider.model_name,
                embedding_dimension=self._embedding_provider.dimension,
                reindexed=reindexed,
            ),
            True,
        )

    def _recover_from_integrity_error(
        self,
        session: Session,
        document_id: uuid.UUID,
        *,
        exc: IntegrityError,
        force_reindex: bool,
        owns_transaction: bool,
    ) -> DocumentIndexingResult:
        """Classify an IntegrityError safely without masking unrelated constraint failures."""
        try:
            document = session.scalar(
                select(Document)
                .where(Document.id == document_id)
                .execution_options(populate_existing=True)
            )
            if document is None:
                self._release_owned_read_transaction(session, owns_transaction)
                raise DocumentNotFoundError(document_id) from exc

            if document.status is not DocumentStatus.COMPLETED:
                status_value = document.status.value
                self._release_owned_read_transaction(session, owns_transaction)
                raise DocumentNotReadyError(
                    document_id,
                    f"Document must have status 'completed' before indexing "
                    f"(current status: '{status_value}').",
                ) from exc

            if not force_reindex and _is_chunk_unique_violation(exc):
                existing_summary = self._get_existing_index_summary(session, document_id)
                if existing_summary is not None:
                    result = self._result_from_summary(document_id, existing_summary)
                    self._release_owned_read_transaction(session, owns_transaction)
                    return result
        except (DocumentNotFoundError, DocumentNotReadyError):
            raise
        except SQLAlchemyError as recovery_exc:
            self._release_owned_read_transaction(session, owns_transaction)
            logger.error(
                "Database recovery failed after IntegrityError (%s).",
                type(recovery_exc).__name__,
            )
            raise DocumentIndexingError(
                "Failed to persist indexed document chunks."
            ) from exc

        self._release_owned_read_transaction(session, owns_transaction)
        logger.error(
            "Database integrity error during indexing (%s).",
            type(exc).__name__,
        )
        raise DocumentIndexingError(
            "Failed to persist indexed document chunks."
        ) from exc

    def _build_chunk_models(
        self,
        document_id: uuid.UUID,
        *,
        text_chunks: list[TextChunk],
        vectors: list[list[float]],
    ) -> list[DocumentChunk]:
        chunk_models: list[DocumentChunk] = []
        for chunk, vector in zip(text_chunks, vectors, strict=True):
            chunk_model = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                token_count=chunk.token_count,
                char_count=chunk.char_count,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                embedding=vector,
                embedding_model=self._embedding_provider.model_name,
            )
            chunk_model.page_spans = [
                DocumentChunkPage(
                    document_page_id=span.document_page_id,
                    page_number=span.page_number,
                    char_start=span.char_start,
                    char_end=span.char_end,
                )
                for span in chunk.page_spans
            ]
            chunk_models.append(chunk_model)
        return chunk_models

    def _result_from_summary(
        self,
        document_id: uuid.UUID,
        summary: tuple[int, int, str | None],
    ) -> DocumentIndexingResult:
        existing_count, existing_tokens, existing_model = summary
        return DocumentIndexingResult(
            document_id=document_id,
            chunk_count=existing_count,
            total_tokens=existing_tokens,
            embedding_model=existing_model or self._embedding_provider.model_name,
            embedding_dimension=self._embedding_provider.dimension,
            reindexed=False,
        )

    @staticmethod
    def _release_owned_read_transaction(
        session: Session,
        owns_transaction: bool,
    ) -> None:
        if owns_transaction and session.in_transaction():
            session.rollback()

    @staticmethod
    def _get_existing_index_summary(
        session: Session,
        document_id: uuid.UUID,
    ) -> tuple[int, int, str | None] | None:
        row = session.execute(
            select(
                func.count(DocumentChunk.id),
                func.coalesce(func.sum(DocumentChunk.token_count), 0),
                func.max(DocumentChunk.embedding_model),
            ).where(DocumentChunk.document_id == document_id)
        ).one()
        count = int(row[0] or 0)
        if count == 0:
            return None
        return count, int(row[1] or 0), row[2]
