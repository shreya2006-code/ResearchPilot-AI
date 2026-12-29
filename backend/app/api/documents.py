"""Document upload, ingestion, and indexing API endpoints."""

from __future__ import annotations

import uuid
from functools import lru_cache

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.schemas import (
    APIErrorResponse,
    DocumentIndexResponse,
    DocumentUploadResponse,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.rag.chunker import HuggingFaceTokenizer, TokenAwareChunker
from app.rag.embeddings import (
    EmbeddingGenerationError,
    SentenceTransformerEmbeddingProvider,
)
from app.services.document_indexing import DocumentIndexingService
from app.services.document_ingestion import DocumentIngestionService
from app.services.exceptions import (
    DocumentIndexingError,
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
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@lru_cache(maxsize=2)
def _get_cached_tokenizer(model_name: str) -> HuggingFaceTokenizer:
    return HuggingFaceTokenizer(model_name)


@lru_cache(maxsize=2)
def _get_cached_embedding_provider(
    model_name: str,
    dimension: int,
    batch_size: int,
    normalize: bool,
    device: str | None,
) -> SentenceTransformerEmbeddingProvider:
    return SentenceTransformerEmbeddingProvider(
        model_name=model_name,
        dimension=dimension,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        device=device,
    )


def get_document_ingestion_service(
    settings: Settings = Depends(get_settings),
) -> DocumentIngestionService:
    """Build a configured DocumentIngestionService from application settings."""
    storage = PDFStorageService(
        upload_dir=settings.resolved_upload_dir,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        chunk_size_bytes=settings.upload_chunk_size_bytes,
    )
    extractor = PyMuPDFExtractor()
    return DocumentIngestionService(storage=storage, extractor=extractor)


def get_document_indexing_service(
    settings: Settings = Depends(get_settings),
) -> DocumentIndexingService:
    """Build a DocumentIndexingService backed by lazy, cached tokenizer and embedder."""
    tokenizer = _get_cached_tokenizer(settings.embedding_model_name)
    chunker = TokenAwareChunker(
        tokenizer,
        target_tokens=settings.chunk_target_tokens,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    embedding_provider = _get_cached_embedding_provider(
        model_name=settings.embedding_model_name,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
        normalize=settings.embedding_normalize,
        device=settings.embedding_device,
    )
    return DocumentIndexingService(
        chunker=chunker,
        embedding_provider=embedding_provider,
    )


def _error_response(
    *,
    status_code: int,
    detail: str,
    error_code: str,
    document_id=None,
) -> JSONResponse:
    payload = APIErrorResponse(
        detail=detail,
        error_code=error_code,
        document_id=document_id,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json", exclude_none=True),
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": APIErrorResponse,
            "description": "Invalid filename, unsupported file type, empty file, or corrupted PDF.",
        },
        status.HTTP_409_CONFLICT: {
            "model": APIErrorResponse,
            "description": "A document with identical content already exists.",
        },
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": APIErrorResponse,
            "description": "Uploaded file exceeds maximum allowed size.",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "model": APIErrorResponse,
            "description": "PDF contains no extractable text or extraction failed.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Internal storage or database persistence failure.",
        },
    },
    summary="Upload and ingest a PDF research paper",
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    ingestion_service: DocumentIngestionService = Depends(
        get_document_ingestion_service
    ),
) -> DocumentUploadResponse | JSONResponse:
    """Validate, store, deduplicate, extract page text, and persist a PDF upload.

    Runs synchronous filesystem I/O, PyMuPDF extraction, and SQLAlchemy persistence
    in a worker threadpool so the FastAPI event loop remains responsive.
    """
    try:
        document = await run_in_threadpool(
            ingestion_service.ingest_pdf,
            db,
            file.file,
            file.filename,
        )
    except InvalidDocumentError as exc:
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
            error_code="invalid_document",
        )
    except FileTooLargeError as exc:
        return _error_response(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
            error_code="file_too_large",
        )
    except DuplicateDocumentError as exc:
        return _error_response(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
            error_code="duplicate_document",
            document_id=exc.existing_document_id,
        )
    except NoExtractableTextError as exc:
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
            error_code="no_extractable_text",
            document_id=exc.document_id,
        )
    except PDFExtractionError as exc:
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
            error_code="pdf_extraction_failed",
        )
    except (StorageError, DocumentPersistenceError):
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process and store the uploaded document.",
            error_code="ingestion_failed",
        )
    finally:
        await file.close()

    return DocumentUploadResponse.model_validate(document)


@router.post(
    "/{document_id}/index",
    response_model=DocumentIndexResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": APIErrorResponse,
            "description": "Document was not found.",
        },
        status.HTTP_409_CONFLICT: {
            "model": APIErrorResponse,
            "description": "Document is not ready for indexing.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Chunking, embedding, or database persistence failed.",
        },
    },
    summary="Chunk and embed an ingested document into pgvector",
)
async def index_document(
    document_id: uuid.UUID,
    force_reindex: bool = Query(
        default=False,
        description="Rebuild chunks and embeddings even if the document is already indexed.",
    ),
    db: Session = Depends(get_db),
    indexing_service: DocumentIndexingService = Depends(get_document_indexing_service),
) -> DocumentIndexResponse | JSONResponse:
    """Chunk extracted document pages and store 384-dim pgvector embeddings.

    Runs synchronous tokenization, SentenceTransformer inference, and database
    persistence inside a worker threadpool to avoid blocking the event loop.
    """
    try:
        result = await run_in_threadpool(
            indexing_service.index_document,
            db,
            document_id,
            force_reindex=force_reindex,
        )
    except DocumentNotFoundError as exc:
        return _error_response(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
            error_code="document_not_found",
            document_id=exc.document_id,
        )
    except DocumentNotReadyError as exc:
        return _error_response(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
            error_code="document_not_ready",
            document_id=exc.document_id,
        )
    except (DocumentIndexingError, EmbeddingGenerationError):
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to index document chunks and embeddings.",
            error_code="indexing_failed",
            document_id=document_id,
        )

    return DocumentIndexResponse(
        document_id=result.document_id,
        status="indexed",
        chunk_count=result.chunk_count,
        total_tokens=result.total_tokens,
        embedding_model=result.embedding_model,
        embedding_dimension=result.embedding_dimension,
        reindexed=result.reindexed,
    )
