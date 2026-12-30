"""Domain exceptions for the PDF document ingestion pipeline."""

from __future__ import annotations

import uuid


class DocumentIngestionError(Exception):
    """Base exception for safe, user-facing PDF ingestion errors."""


class InvalidDocumentError(DocumentIngestionError):
    """Raised when an uploaded file fails filename, magic-byte, or PDF validation."""


class FileTooLargeError(DocumentIngestionError):
    """Raised when an uploaded file exceeds the configured maximum upload size."""

    def __init__(self, max_size_bytes: int) -> None:
        self.max_size_bytes = max_size_bytes
        super().__init__(
            f"Uploaded file exceeds the maximum allowed size of {max_size_bytes} bytes."
        )


class DuplicateDocumentError(DocumentIngestionError):
    """Raised when a document with the same SHA-256 content hash already exists."""

    def __init__(self, existing_document_id: uuid.UUID, sha256_hash: str) -> None:
        self.existing_document_id = existing_document_id
        self.sha256_hash = sha256_hash
        super().__init__(
            f"A document with identical content already exists (document ID: {existing_document_id})."
        )


class NoExtractableTextError(DocumentIngestionError):
    """Raised when a PDF opens cleanly but contains no extractable text (e.g. scanned PDF)."""

    def __init__(
        self,
        *,
        page_count: int = 0,
        document_id: uuid.UUID | None = None,
    ) -> None:
        self.page_count = page_count
        self.document_id = document_id
        super().__init__(
            "No extractable text was found in this PDF. "
            "Scanned or image-only PDFs are not supported without OCR."
        )


class PDFExtractionError(DocumentIngestionError):
    """Raised when PyMuPDF fails while extracting text from an opened PDF."""


class DocumentLimitExceededError(DocumentIngestionError):
    """Raised when a PDF exceeds configured page-count or extracted-text limits."""

    def __init__(
        self,
        message: str,
        *,
        limit_name: str,
        limit_value: int,
        actual_value: int | None = None,
        page_number: int | None = None,
        document_id: uuid.UUID | None = None,
    ) -> None:
        self.limit_name = limit_name
        self.limit_value = limit_value
        self.actual_value = actual_value
        self.page_number = page_number
        self.document_id = document_id
        super().__init__(message)


class StorageError(DocumentIngestionError):
    """Raised when persisting or cleaning up a PDF file on disk fails."""


class DocumentPersistenceError(DocumentIngestionError):
    """Raised when persisting document metadata or extracted pages to PostgreSQL fails."""


class DocumentNotFoundError(DocumentIngestionError):
    """Raised when a requested document ID does not exist."""

    def __init__(self, document_id: uuid.UUID) -> None:
        self.document_id = document_id
        super().__init__(f"Document '{document_id}' was not found.")


class DocumentNotReadyError(DocumentIngestionError):
    """Raised when a document is not in a valid state for indexing."""

    def __init__(self, document_id: uuid.UUID, reason: str) -> None:
        self.document_id = document_id
        super().__init__(reason)


class DocumentIndexingError(DocumentIngestionError):
    """Raised when chunking, embedding, or persisting indexed chunks fails."""


class RetrievalError(Exception):
    """Base exception for safe, user-facing hybrid retrieval errors."""


class InvalidQueryError(RetrievalError):
    """Raised when a search query or retrieval filter parameter is empty or invalid."""
