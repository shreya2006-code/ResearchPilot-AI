"""Comprehensive tests for PDF storage, validation, extraction, and upload API."""

from __future__ import annotations

import hashlib
import io
import uuid
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import get_document_ingestion_service
from app.core.config import Settings, get_settings
from app.core.database import get_db, get_metadata
from app.main import create_app
from app.models import Document, DocumentPage, DocumentStatus
from app.services.document_ingestion import DocumentIngestionService
from app.services.exceptions import (
    DocumentPersistenceError,
    FileTooLargeError,
    InvalidDocumentError,
)
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService, sanitize_original_filename


def _build_pdf_bytes(
    pages: list[str | None],
    *,
    password: str | None = None,
) -> bytes:
    """Create a real PDF in memory using PyMuPDF.

    Pass ``None`` or ``""`` for a blank page without text.
    """
    pdf = pymupdf.open()
    try:
        for content in pages:
            page = pdf.new_page()
            if content:
                page.insert_text((72, 72), content)
        if password is not None:
            return pdf.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=password,
            )
        return pdf.tobytes()
    finally:
        pdf.close()


@pytest.fixture
def isolated_engine() -> Generator[Engine, None, None]:
    """Isolated in-memory SQLite engine safe for FastAPI threadpool execution."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    metadata = get_metadata()
    metadata.create_all(engine)
    try:
        yield engine
    finally:
        metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def session_factory(isolated_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=isolated_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


@pytest.fixture
def upload_dir(tmp_path: Path) -> Path:
    return tmp_path / "data" / "uploads"


@pytest.fixture
def test_client(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> Generator[TestClient, None, None]:
    """FastAPI TestClient wired to isolated temp storage and in-memory DB."""
    app = create_app()
    test_settings = Settings(
        _env_file=None,
        upload_dir=upload_dir,
        max_upload_size_bytes=512 * 1024,
        upload_chunk_size_bytes=1024,
    )

    def override_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def override_ingestion_service() -> DocumentIngestionService:
        storage = PDFStorageService(
            upload_dir=upload_dir,
            max_upload_size_bytes=test_settings.max_upload_size_bytes,
            chunk_size_bytes=test_settings.upload_chunk_size_bytes,
            project_root=upload_dir.parents[1],
        )
        return DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = override_ingestion_service

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


# --- Filename sanitization and streaming storage unit tests ---


@pytest.mark.parametrize(
    "bad_filename",
    [
        None,
        "",
        "   ",
        "../secret.pdf",
        "..\\secret.pdf",
        "nested/paper.pdf",
        "nested\\paper.pdf",
        "paper\x00.pdf",
        "notes.txt",
        "archive.pdf.exe",
        ".pdf",
        f"{'a' * 252}.pdf",
    ],
)
def test_sanitize_original_filename_rejects_unsafe_or_non_pdf_names(
    bad_filename: str | None,
) -> None:
    with pytest.raises(InvalidDocumentError):
        sanitize_original_filename(bad_filename)


def test_storage_streams_without_reading_past_size_limit(upload_dir: Path) -> None:
    max_bytes = 2048

    class TrackingStream(io.RawIOBase):
        def __init__(self) -> None:
            self.bytes_read = 0
            self._first = True

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            chunk_len = 1024 if size <= 0 else size
            if self._first:
                self._first = False
                data = b"%PDF-1.7\n" + (b"x" * (chunk_len - 9))
            else:
                data = b"y" * chunk_len
            self.bytes_read += len(data)
            return data

    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=max_bytes,
        chunk_size_bytes=1024,
    )
    stream = TrackingStream()

    with pytest.raises(FileTooLargeError):
        storage.store_stream(stream, "huge_paper.pdf")

    # Should abort right after crossing max_bytes (3 * 1024 = 3072) and leave no files.
    assert stream.bytes_read <= max_bytes + 1024
    assert list(upload_dir.glob("*")) == []


# --- End-to-end API upload and persistence tests ---


def test_valid_single_page_pdf_upload_and_persistence(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Attention Is All You Need"])
    expected_sha256 = hashlib.sha256(pdf_bytes).hexdigest()

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("vaswani_2017.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    doc_id = uuid.UUID(body["id"])
    assert body["original_filename"] == "vaswani_2017.pdf"
    assert body["status"] == "completed"
    assert body["page_count"] == 1
    assert body["file_size_bytes"] == len(pdf_bytes)
    assert body["content_type"] == "application/pdf"
    assert body["sha256_hash"] == expected_sha256

    stored_files = list(upload_dir.glob("*.pdf"))
    assert len(stored_files) == 1
    assert stored_files[0].name != "vaswani_2017.pdf"
    assert stored_files[0].read_bytes() == pdf_bytes

    with session_factory() as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        assert doc.original_filename == "vaswani_2017.pdf"
        assert doc.stored_filename == stored_files[0].name
        assert doc.storage_path == f"data/uploads/{stored_files[0].name}"
        assert doc.status is DocumentStatus.COMPLETED
        assert doc.page_count == 1
        assert doc.error_message is None
        assert len(doc.pages) == 1
        assert doc.pages[0].page_number == 1
        assert "Attention Is All You Need" in doc.pages[0].extracted_text
        assert doc.pages[0].char_count == len(doc.pages[0].extracted_text)


def test_multipage_pdf_extraction_preserves_order_and_empty_pages(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one: Abstract",
            None,  # Blank / figure-only page with no extractable text
            "Page three: Experimental Results",
        ]
    )

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("multi_page.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["page_count"] == 3
    assert body["status"] == "completed"

    with session_factory() as session:
        pages = session.scalars(
            select(DocumentPage)
            .where(DocumentPage.document_id == uuid.UUID(body["id"]))
            .order_by(DocumentPage.page_number)
        ).all()
        assert [p.page_number for p in pages] == [1, 2, 3]
        assert "Page one: Abstract" in pages[0].extracted_text
        assert pages[0].char_count == len(pages[0].extracted_text)
        assert pages[1].extracted_text == ""
        assert pages[1].char_count == 0
        assert "Page three: Experimental Results" in pages[2].extracted_text
        assert pages[2].char_count == len(pages[2].extracted_text)


def test_invalid_file_extension_is_rejected_without_creating_files_or_rows(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Actually PDF bytes but wrong extension"])

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("paper.txt", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "invalid_document"
    assert not upload_dir.exists() or list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


def test_invalid_pdf_magic_bytes_is_rejected_even_with_pdf_mime_and_extension(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    fake_pdf_bytes = b"This is plain text pretending to be a PDF document."

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("spoofed.pdf", fake_pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "invalid_document"
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


def test_corrupted_pdf_is_rejected_and_cleaned_up(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    corrupted_bytes = b"%PDF-1.7\nthis is corrupted binary payload not a real xref"

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("corrupted.pdf", corrupted_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["error_code"] == "invalid_document"
    assert str(upload_dir) not in response.text
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


def test_password_protected_pdf_is_rejected_and_cleaned_up(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    encrypted_bytes = _build_pdf_bytes(["Secret research notes"], password="secret")

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("encrypted.pdf", encrypted_bytes, "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "invalid_document"
    assert "Password-protected" in response.json()["detail"]
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


def test_empty_upload_is_rejected_and_leaves_no_files(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "invalid_document"
    assert "empty" in response.json()["detail"].lower()
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


def test_oversized_upload_returns_413_and_cleans_up(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    app = create_app()
    small_limit_bytes = 256
    pdf_bytes = _build_pdf_bytes(["Long enough to exceed 256 bytes"])
    assert len(pdf_bytes) > small_limit_bytes

    def override_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def override_service() -> DocumentIngestionService:
        storage = PDFStorageService(
            upload_dir=upload_dir,
            max_upload_size_bytes=small_limit_bytes,
            chunk_size_bytes=128,
            project_root=upload_dir.parents[1],
        )
        return DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = override_service

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("too_large.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 413
    assert response.json()["error_code"] == "file_too_large"
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


def test_duplicate_pdf_upload_returns_409_and_cleans_up_duplicate_file(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Unique scientific paper content"])

    first = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("paper_v1.pdf", pdf_bytes, "application/pdf")},
    )
    assert first.status_code == 201
    first_id = first.json()["id"]

    second = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("paper_v1_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert second.status_code == 409
    body = second.json()
    assert body["error_code"] == "duplicate_document"
    assert body["document_id"] == first_id
    assert first_id in body["detail"]

    # Only the original stored file and DB row should remain.
    assert len(list(upload_dir.glob("*.pdf"))) == 1
    with session_factory() as session:
        assert len(session.scalars(select(Document)).all()) == 1


def test_scanned_pdf_with_no_extractable_text_marks_document_failed_and_returns_422(
    test_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    blank_pdf_bytes = _build_pdf_bytes([None, None])

    response = test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("scanned_paper.pdf", blank_pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "no_extractable_text"
    assert "OCR" in body["detail"]
    doc_id = uuid.UUID(body["document_id"])

    with session_factory() as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        assert doc.status is DocumentStatus.FAILED
        assert doc.page_count == 2
        assert doc.error_message is not None
        assert "OCR" in doc.error_message
        assert session.scalars(select(DocumentPage)).all() == []


# --- Failure recovery, cleanup, and transaction rollback tests ---


def test_initial_db_persistence_failure_rolls_back_and_deletes_stored_file(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Paper whose initial commit fails"])
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    with session_factory() as session:
        original_commit = session.commit
        session.commit = MagicMock(  # type: ignore[method-assign]
            side_effect=OperationalError("INSERT", {}, Exception("db down"))
        )

        with pytest.raises(DocumentPersistenceError):
            service.ingest_pdf(session, io.BytesIO(pdf_bytes), "db_fail.pdf")

        session.commit = original_commit  # type: ignore[method-assign]

    # Stored file must be deleted and zero rows committed.
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []
        assert session.scalars(select(DocumentPage)).all() == []


def test_page_persistence_failure_rolls_back_pages_and_marks_document_failed(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Page 1 text", "Page 2 text"])
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    with session_factory() as session:
        real_commit = session.commit
        commit_count = 0

        def fail_on_third_commit() -> None:
            nonlocal commit_count
            commit_count += 1
            # Commit 1 = pending, Commit 2 = processing, Commit 3 = pages + completed
            if commit_count == 3:
                raise OperationalError("INSERT document_pages", {}, Exception("disk full"))
            real_commit()

        session.commit = fail_on_third_commit  # type: ignore[method-assign]

        with pytest.raises(DocumentPersistenceError):
            service.ingest_pdf(session, io.BytesIO(pdf_bytes), "page_commit_fail.pdf")

    with session_factory() as session:
        docs = session.scalars(select(Document)).all()
        pages = session.scalars(select(DocumentPage)).all()
        assert len(docs) == 1
        assert docs[0].status is DocumentStatus.FAILED
        assert docs[0].error_message == "Failed to persist extracted document pages."
        assert pages == []


def test_lifecycle_transitions_pending_processing_completed(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Lifecycle verification paper"])
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())
    observed_statuses: list[DocumentStatus] = []

    with session_factory() as session:
        real_commit = session.commit

        def record_status_on_commit() -> None:
            real_commit()
            doc = session.scalars(select(Document)).first()
            if doc is not None:
                observed_statuses.append(doc.status)

        session.commit = record_status_on_commit  # type: ignore[method-assign]
        doc = service.ingest_pdf(session, io.BytesIO(pdf_bytes), "lifecycle.pdf")

    assert doc.status is DocumentStatus.COMPLETED
    assert observed_statuses == [
        DocumentStatus.PENDING,
        DocumentStatus.PROCESSING,
        DocumentStatus.COMPLETED,
    ]
