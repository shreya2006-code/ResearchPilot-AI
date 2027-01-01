"""Document upload, ingestion, indexing, and management API endpoints."""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.schemas import (
    APIErrorResponse,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentIndexResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    IndexingStatus,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.rag.chunker import TokenAwareChunker
from app.rag.embeddings import EmbeddingGenerationError
from app.services.document_indexing import DocumentIndexingService
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_management import (
    DEFAULT_LIST_LIMIT,
    MAX_LIST_LIMIT,
    DocumentManagementService,
    DocumentSummary,
)
from app.services.exceptions import (
    DocumentIndexingError,
    DocumentLimitExceededError,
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
from app.services.model_registry import (
    get_shared_bm25_retriever,
    get_shared_document_lock_manager,
    get_shared_embedding_provider,
    get_shared_tokenizer,
)
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def get_document_ingestion_service(
    settings: Settings = Depends(get_settings),
) -> DocumentIngestionService:
    """Build a configured DocumentIngestionService from application settings."""
    storage = PDFStorageService(
        upload_dir=settings.resolved_upload_dir,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        chunk_size_bytes=settings.upload_chunk_size_bytes,
    )
    extractor = PyMuPDFExtractor(
        max_pages=settings.max_pdf_pages,
        max_page_chars=settings.max_pdf_page_chars,
        max_total_chars=settings.max_pdf_extracted_chars,
    )
    return DocumentIngestionService(storage=storage, extractor=extractor)


def get_document_indexing_service(
    settings: Settings = Depends(get_settings),
) -> DocumentIndexingService:
    """Build a DocumentIndexingService backed by the process-shared tokenizer and embedder."""
    tokenizer = get_shared_tokenizer(settings)
    chunker = TokenAwareChunker(
        tokenizer,
        target_tokens=settings.chunk_target_tokens,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    embedding_provider = get_shared_embedding_provider(settings)
    lock_manager = get_shared_document_lock_manager()
    return DocumentIndexingService(
        chunker=chunker,
        embedding_provider=embedding_provider,
        lock_manager=lock_manager,
    )


def get_document_management_service(
    settings: Settings = Depends(get_settings),
) -> DocumentManagementService:
    """Build a DocumentManagementService reusing storage and shared BM25 cache invalidation."""
    storage = PDFStorageService(
        upload_dir=settings.resolved_upload_dir,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        chunk_size_bytes=settings.upload_chunk_size_bytes,
    )
    bm25_retriever = get_shared_bm25_retriever()
    return DocumentManagementService(
        storage=storage,
        bm25_retriever=bm25_retriever,
    )


def _to_document_detail_response(summary: DocumentSummary) -> DocumentDetailResponse:
    return DocumentDetailResponse(
        id=summary.id,
        original_filename=summary.original_filename,
        status=summary.status,
        page_count=summary.page_count,
        file_size_bytes=summary.file_size_bytes,
        content_type=summary.content_type,
        sha256_hash=summary.sha256_hash,
        error_message=summary.error_message,
        created_at=summary.created_at,
        updated_at=summary.updated_at,
        is_indexed=summary.is_indexed,
        chunk_count=summary.chunk_count,
        total_tokens=summary.total_tokens,
        embedding_model=summary.embedding_model,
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
            "description": (
                "PDF contains no extractable text, exceeds configured page or "
                "extracted-text limits, or extraction failed."
            ),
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
    auto_index: bool = Query(
        default=False,
        description=(
            "When true, automatically chunk and embed the document into pgvector "
            "after ingestion completes."
        ),
    ),
    db: Session = Depends(get_db),
    ingestion_service: DocumentIngestionService = Depends(
        get_document_ingestion_service
    ),
    indexing_service: DocumentIndexingService = Depends(
        get_document_indexing_service
    ),
) -> DocumentUploadResponse | JSONResponse:
    """Validate, store, deduplicate, extract page text, and persist a PDF upload.

    When ``auto_index=true``, sequentially invokes ``DocumentIndexingService``
    after ingestion commits and the uploaded multipart file is closed. If
    automatic indexing fails, returns HTTP 201 with ``indexing_status='failed'``
    while preserving the ingested document and stored PDF for manual retry.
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
    except DocumentLimitExceededError as exc:
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
            error_code="document_limit_exceeded",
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

    # Snapshot committed document fields before optional indexing so any
    # rollback inside indexing cannot expire ORM attributes needed for response.
    base_response = DocumentUploadResponse.model_validate(document)

    if not auto_index:
        return base_response

    is_indexed = False
    indexing_status: IndexingStatus = "failed"
    chunk_count = 0
    total_tokens = 0
    embedding_model: str | None = None
    indexing_error: str | None = None

    try:
        index_result = await run_in_threadpool(
            indexing_service.index_document,
            db,
            base_response.id,
            force_reindex=False,
        )
    except Exception as exc:
        logger.warning(
            "Automatic indexing failed after document upload (%s).",
            type(exc).__name__,
        )
        indexing_status = "failed"
        indexing_error = (
            "Document was uploaded and extracted, but automatic indexing failed. "
            f"Retry manual indexing via POST /api/v1/documents/{base_response.id}/index."
        )
    else:
        is_indexed = True
        indexing_status = "indexed"
        chunk_count = index_result.chunk_count
        total_tokens = index_result.total_tokens
        embedding_model = index_result.embedding_model

    return base_response.model_copy(
        update={
            "is_indexed": is_indexed,
            "indexing_status": indexing_status,
            "chunk_count": chunk_count,
            "total_tokens": total_tokens,
            "embedding_model": embedding_model,
            "indexing_error": indexing_error,
        }
    )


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


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Internal database error while listing documents.",
        },
    },
    summary="List uploaded documents with indexing metadata",
)
async def list_documents(
    limit: int = Query(
        default=DEFAULT_LIST_LIMIT,
        ge=1,
        le=MAX_LIST_LIMIT,
        description="Maximum number of documents to return.",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Number of documents to skip before returning results.",
    ),
    db: Session = Depends(get_db),
    management_service: DocumentManagementService = Depends(
        get_document_management_service
    ),
) -> DocumentListResponse | JSONResponse:
    """Return a paginated, deterministically ordered list of documents and indexing state."""
    try:
        result = await run_in_threadpool(
            management_service.list_documents,
            db,
            limit=limit,
            offset=offset,
        )
    except DocumentPersistenceError:
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to list documents.",
            error_code="document_list_failed",
        )

    return DocumentListResponse(
        items=[_to_document_detail_response(item) for item in result.items],
        total=result.total,
        limit=result.limit,
        offset=result.offset,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": APIErrorResponse,
            "description": "Document was not found.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Internal database error while retrieving document details.",
        },
    },
    summary="Retrieve metadata and indexing readiness for a single document",
)
async def get_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    management_service: DocumentManagementService = Depends(
        get_document_management_service
    ),
) -> DocumentDetailResponse | JSONResponse:
    """Fetch complete document metadata and indexing summary."""
    try:
        summary = await run_in_threadpool(
            management_service.get_document,
            db,
            document_id,
        )
    except DocumentNotFoundError as exc:
        return _error_response(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
            error_code="document_not_found",
            document_id=exc.document_id,
        )
    except DocumentPersistenceError:
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document details.",
            error_code="document_fetch_failed",
            document_id=document_id,
        )

    return _to_document_detail_response(summary)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "model": APIErrorResponse,
            "description": "Document was not found.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Internal database error while deleting the document.",
        },
    },
    summary="Delete a document, its indexed chunks, and its stored PDF",
)
async def delete_document(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
    management_service: DocumentManagementService = Depends(
        get_document_management_service
    ),
) -> DocumentDeleteResponse | JSONResponse:
    """Delete a document record (cascading pages/chunks), remove its PDF, and invalidate BM25."""
    try:
        result = await run_in_threadpool(
            management_service.delete_document,
            db,
            document_id,
        )
    except DocumentNotFoundError as exc:
        return _error_response(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
            error_code="document_not_found",
            document_id=exc.document_id,
        )
    except DocumentPersistenceError:
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete the document.",
            error_code="document_delete_failed",
            document_id=document_id,
        )

    return DocumentDeleteResponse(
        document_id=result.document_id,
        original_filename=result.original_filename,
        status="deleted",
    )
