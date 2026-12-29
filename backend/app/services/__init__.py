"""Application domain services for ResearchPilot AI."""

from app.services.document_indexing import (
    DocumentIndexingResult,
    DocumentIndexingService,
)
from app.services.document_ingestion import DocumentIngestionService
from app.services.exceptions import (
    DocumentIndexingError,
    DocumentIngestionError,
    DocumentNotFoundError,
    DocumentNotReadyError,
    DocumentPersistenceError,
    DuplicateDocumentError,
    FileTooLargeError,
    InvalidDocumentError,
    NoExtractableTextError,
    PDFExtractionError,
    StorageError,
)
from app.services.pdf_extractor import (
    ExtractedPage,
    PDFExtractionResult,
    PyMuPDFExtractor,
)
from app.services.storage import (
    PDFStorageService,
    StoredFile,
    sanitize_original_filename,
)

__all__ = [
    "DocumentIndexingError",
    "DocumentIndexingResult",
    "DocumentIndexingService",
    "DocumentIngestionError",
    "DocumentIngestionService",
    "DocumentNotFoundError",
    "DocumentNotReadyError",
    "DocumentPersistenceError",
    "DuplicateDocumentError",
    "ExtractedPage",
    "FileTooLargeError",
    "InvalidDocumentError",
    "NoExtractableTextError",
    "PDFExtractionError",
    "PDFExtractionResult",
    "PDFStorageService",
    "PyMuPDFExtractor",
    "StorageError",
    "StoredFile",
    "sanitize_original_filename",
]
