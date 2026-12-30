"""End-to-end PDF document ingestion service coordinating storage, extraction, and persistence."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import Document, DocumentPage, DocumentStatus
from app.services.exceptions import (
    DocumentLimitExceededError,
    DocumentPersistenceError,
    DuplicateDocumentError,
    InvalidDocumentError,
    NoExtractableTextError,
    PDFExtractionError,
)
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

logger = logging.getLogger(__name__)


class DocumentIngestionService:
    """Orchestrates validation, storage, deduplication, extraction, and DB persistence."""

    def __init__(
        self,
        storage: PDFStorageService,
        extractor: PyMuPDFExtractor,
    ) -> None:
        self._storage = storage
        self._extractor = extractor

    def ingest_pdf(
        self,
        session: Session,
        file_stream: BinaryIO,
        original_filename: str | None,
    ) -> Document:
        """Execute the full PDF ingestion lifecycle (`pending -> processing -> completed`).

        Cleans up stored files when pre-persistence validation, duplicate detection,
        or initial DB persistence fails. When processing, extraction, or page
        persistence fails after a ``Document`` record exists, transitions the
        document to ``failed`` with a safe error message, guarantees no partial
        page rows remain, and deletes the physical PDF only if the ``failed``
        database update succeeds.
        """
        stored_file = self._storage.store_stream(file_stream, original_filename)

        # 1. Duplicate check via SHA-256 content hash.
        try:
            existing_id = self._find_duplicate_document_id(
                session,
                stored_file.sha256_hash,
            )
        except SQLAlchemyError as exc:
            session.rollback()
            self._storage.delete_file(stored_file.absolute_path)
            logger.error("Duplicate lookup failed (%s).", type(exc).__name__)
            raise DocumentPersistenceError(
                "Failed to check for existing documents."
            ) from exc

        if existing_id is not None:
            self._storage.delete_file(stored_file.absolute_path)
            raise DuplicateDocumentError(
                existing_document_id=existing_id,
                sha256_hash=stored_file.sha256_hash,
            )

        # 2. Structural PDF validation via PyMuPDF before creating a DB record.
        try:
            self._extractor.validate_pdf(stored_file.absolute_path)
        except Exception:
            self._storage.delete_file(stored_file.absolute_path)
            raise

        # 3. Create initial Document record in `pending` state.
        document = Document(
            original_filename=stored_file.original_filename,
            stored_filename=stored_file.stored_filename,
            storage_path=stored_file.storage_path,
            content_type="application/pdf",
            file_size_bytes=stored_file.file_size_bytes,
            sha256_hash=stored_file.sha256_hash,
            status=DocumentStatus.PENDING,
        )
        try:
            session.add(document)
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            self._storage.delete_file(stored_file.absolute_path)
            logger.error("Initial document persistence failed (%s).", type(exc).__name__)
            raise DocumentPersistenceError(
                "Failed to persist document metadata."
            ) from exc

        # 4. Transition to `processing`.
        try:
            document.status = DocumentStatus.PROCESSING
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Failed to transition document to processing (%s).",
                type(exc).__name__,
            )
            self._fail_and_cleanup_stored_file(
                session,
                document,
                stored_file.absolute_path,
                error_message="Failed to update document processing status.",
            )
            raise DocumentPersistenceError(
                "Failed to update document processing status."
            ) from exc

        # 5. Extract page-level text via PyMuPDF.
        try:
            extraction_result = self._extractor.extract_pages(stored_file.absolute_path)
        except NoExtractableTextError as exc:
            self._fail_and_cleanup_stored_file(
                session,
                document,
                stored_file.absolute_path,
                error_message=str(exc),
                page_count=exc.page_count,
            )
            exc.document_id = document.id
            raise
        except DocumentLimitExceededError as exc:
            self._fail_and_cleanup_stored_file(
                session,
                document,
                stored_file.absolute_path,
                error_message=str(exc),
            )
            exc.document_id = document.id
            raise
        except (PDFExtractionError, InvalidDocumentError) as exc:
            self._fail_and_cleanup_stored_file(
                session,
                document,
                stored_file.absolute_path,
                error_message=str(exc),
            )
            raise
        except Exception as exc:
            logger.error("Unexpected PDF extraction error (%s).", type(exc).__name__)
            safe_message = "Failed to extract text from the uploaded PDF."
            self._fail_and_cleanup_stored_file(
                session,
                document,
                stored_file.absolute_path,
                error_message=safe_message,
            )
            raise PDFExtractionError(safe_message) from exc

        # 6. Atomically persist all DocumentPage rows and mark Document `completed`.
        page_models = [
            DocumentPage(
                document_id=document.id,
                page_number=page.page_number,
                extracted_text=page.extracted_text,
                char_count=page.char_count,
            )
            for page in extraction_result.pages
        ]
        try:
            session.add_all(page_models)
            document.page_count = extraction_result.page_count
            document.status = DocumentStatus.COMPLETED
            document.error_message = None
            session.commit()
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error("Failed to persist extracted pages (%s).", type(exc).__name__)
            self._fail_and_cleanup_stored_file(
                session,
                document,
                stored_file.absolute_path,
                error_message="Failed to persist extracted document pages.",
            )
            raise DocumentPersistenceError(
                "Failed to persist extracted document pages."
            ) from exc

        session.refresh(document)
        return document

    def _fail_and_cleanup_stored_file(
        self,
        session: Session,
        document: Document,
        file_path: Path,
        *,
        error_message: str,
        page_count: int | None = None,
    ) -> None:
        """Mark a document FAILED and remove its physical PDF only if DB update succeeds.

        If persisting the FAILED status fails, retains the physical PDF so the
        database record does not point to a deleted file while still pending or
        processing. Filesystem cleanup errors are logged safely and never mask
        the original ingestion exception.
        """
        failed_persisted = self._mark_document_failed(
            session,
            document,
            error_message=error_message,
            page_count=page_count,
        )
        if not failed_persisted:
            return

        try:
            self._storage.delete_file(file_path)
        except Exception as exc:
            logger.warning(
                "Failed to delete stored PDF after marking document failed (%s).",
                type(exc).__name__,
            )

    @staticmethod
    def _find_duplicate_document_id(
        session: Session,
        sha256_hash: str,
    ) -> uuid.UUID | None:
        statement = (
            select(Document.id)
            .where(
                Document.sha256_hash == sha256_hash,
                Document.status != DocumentStatus.FAILED,
            )
            .limit(1)
        )
        return session.scalar(statement)

    @staticmethod
    def _mark_document_failed(
        session: Session,
        document: Document,
        *,
        error_message: str,
        page_count: int | None = None,
    ) -> bool:
        """Persist a safe `failed` state on an existing Document record.

        Returns True when the database commit succeeds, False otherwise.
        """
        try:
            document.status = DocumentStatus.FAILED
            document.error_message = error_message
            if page_count is not None:
                document.page_count = page_count
            session.commit()
            return True
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error(
                "Failed to record document failure status (%s).",
                type(exc).__name__,
            )
            return False
