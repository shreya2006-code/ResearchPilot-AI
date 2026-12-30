"""Application domain services for ResearchPilot AI."""

from app.services.document_indexing import (
    DocumentIndexingResult,
    DocumentIndexingService,
)
from app.services.document_ingestion import DocumentIngestionService
from app.services.exceptions import (
    DocumentIndexingError,
    DocumentIngestionError,
    DocumentLimitExceededError,
    DocumentNotFoundError,
    DocumentNotReadyError,
    DocumentPersistenceError,
    DuplicateDocumentError,
    FileTooLargeError,
    InvalidDocumentError,
    InvalidQueryError,
    NoExtractableTextError,
    PDFExtractionError,
    RetrievalError,
    StorageError,
)
from app.services.hybrid_retrieval import (
    MAX_CANDIDATE_K,
    MAX_QUERY_LENGTH,
    HybridRetrievalService,
    HybridSearchResult,
    RetrieverProtocol,
)
from app.services.model_registry import (
    clear_model_registry,
    get_shared_bm25_retriever,
    get_shared_embedding_provider,
    get_shared_reranker,
    get_shared_tokenizer,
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
    "DocumentLimitExceededError",
    "DocumentNotFoundError",
    "DocumentNotReadyError",
    "DocumentPersistenceError",
    "DuplicateDocumentError",
    "ExtractedPage",
    "FileTooLargeError",
    "HybridRetrievalService",
    "HybridSearchResult",
    "InvalidDocumentError",
    "InvalidQueryError",
    "MAX_CANDIDATE_K",
    "MAX_QUERY_LENGTH",
    "NoExtractableTextError",
    "PDFExtractionError",
    "PDFExtractionResult",
    "PDFStorageService",
    "PyMuPDFExtractor",
    "RetrievalError",
    "RetrieverProtocol",
    "StorageError",
    "StoredFile",
    "clear_model_registry",
    "get_shared_bm25_retriever",
    "get_shared_embedding_provider",
    "get_shared_reranker",
    "get_shared_tokenizer",
    "sanitize_original_filename",
]
