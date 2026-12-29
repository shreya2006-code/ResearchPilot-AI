"""Document upload and ingestion API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.schemas import APIErrorResponse, DocumentUploadResponse
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.services.document_ingestion import DocumentIngestionService
from app.services.exceptions import (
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
