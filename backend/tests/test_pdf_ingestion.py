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
    DocumentLimitExceededError,
    DocumentPersistenceError,
    FileTooLargeError,
    InvalidDocumentError,
    NoExtractableTextError,
    PDFExtractionError,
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
    upload_dir: Path,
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

    # Physical PDF is deleted once FAILED status is persisted; DB metadata stays intact.
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        assert doc.status is DocumentStatus.FAILED
        assert doc.page_count == 2
        assert doc.storage_path.startswith("data/uploads/")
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

    # Stored PDF is deleted once FAILED status is persisted; DB metadata is preserved.
    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        docs = session.scalars(select(Document)).all()
        pages = session.scalars(select(DocumentPage)).all()
        assert len(docs) == 1
        assert docs[0].status is DocumentStatus.FAILED
        assert docs[0].storage_path.startswith("data/uploads/")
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


# --- Priority 2: PDF page-count and extracted-text resource limit tests ---


def _make_limited_client(
    *,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
    max_pdf_pages: int = 500,
    max_pdf_page_chars: int = 200_000,
    max_pdf_extracted_chars: int = 5_000_000,
) -> TestClient:
    test_settings = Settings(
        _env_file=None,
        upload_dir=upload_dir,
        max_upload_size_bytes=512 * 1024,
        upload_chunk_size_bytes=1024,
        max_pdf_pages=max_pdf_pages,
        max_pdf_page_chars=max_pdf_page_chars,
        max_pdf_extracted_chars=max_pdf_extracted_chars,
    )
    app = create_app(settings=test_settings)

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
        extractor = PyMuPDFExtractor(
            max_pages=test_settings.max_pdf_pages,
            max_page_chars=test_settings.max_pdf_page_chars,
            max_total_chars=test_settings.max_pdf_extracted_chars,
        )
        return DocumentIngestionService(storage=storage, extractor=extractor)

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = override_ingestion_service
    return TestClient(app)


def test_pdf_exactly_at_page_limit_is_accepted_and_one_above_is_rejected_cleanly(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_3_pages = _build_pdf_bytes(["Page 1", "Page 2", "Page 3"])
    pdf_4_pages = _build_pdf_bytes(["Page 1", "Page 2", "Page 3", "Page 4"])

    with _make_limited_client(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_pdf_pages=3,
    ) as client:
        # 1. One page above limit -> 422, no DB row, no stored file, no path leakage
        over_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("four_pages.pdf", pdf_4_pages, "application/pdf")},
        )
        assert over_resp.status_code == 422
        over_body = over_resp.json()
        assert over_body["error_code"] == "document_limit_exceeded"
        assert "3 pages" in over_body["detail"]
        assert "document_id" not in over_body
        assert str(upload_dir) not in over_resp.text
        assert list(upload_dir.glob("*")) == []
        with session_factory() as session:
            assert session.scalars(select(Document)).all() == []
            assert session.scalars(select(DocumentPage)).all() == []

        # 2. Exactly at page limit (3 pages) -> 201 accepted
        ok_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("three_pages.pdf", pdf_3_pages, "application/pdf")},
        )
        assert ok_resp.status_code == 201
        assert ok_resp.json()["page_count"] == 3
        assert ok_resp.json()["status"] == "completed"


def test_page_exceeding_per_page_char_limit_marks_document_failed_with_no_partial_pages(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Short first page.",
            "Second page has way too many characters for the configured page limit.",
            "Third page should never be persisted.",
        ]
    )

    with _make_limited_client(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_pdf_pages=10,
        max_pdf_page_chars=40,
        max_pdf_extracted_chars=500,
    ) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("dense_page.pdf", pdf_bytes, "application/pdf")},
        )

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "document_limit_exceeded"
    assert "40 characters per page" in body["detail"]
    assert str(upload_dir) not in resp.text
    doc_id = uuid.UUID(body["document_id"])

    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        assert doc.status is DocumentStatus.FAILED
        assert doc.storage_path.startswith("data/uploads/")
        assert doc.error_message is not None
        assert "40 characters per page" in doc.error_message
        assert session.scalars(select(DocumentPage)).all() == []


def test_document_exceeding_total_char_limit_marks_document_failed_with_no_partial_pages(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one text: twenty-five.",
            "Page two text: twenty-five.",
            "Page three pushes total over limit.",
        ]
    )

    with _make_limited_client(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_pdf_pages=10,
        max_pdf_page_chars=50,
        max_pdf_extracted_chars=65,
    ) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("long_doc.pdf", pdf_bytes, "application/pdf")},
        )

    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "document_limit_exceeded"
    assert "65 characters" in body["detail"]
    assert str(upload_dir) not in resp.text
    doc_id = uuid.UUID(body["document_id"])

    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        doc = session.get(Document, doc_id)
        assert doc is not None
        assert doc.status is DocumentStatus.FAILED
        assert doc.storage_path.startswith("data/uploads/")
        assert doc.error_message is not None
        assert "65 characters" in doc.error_message
        assert session.scalars(select(DocumentPage)).all() == []


def test_pdf_exactly_at_extracted_text_limits_is_accepted(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
    tmp_path: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Exact page one content.",
            "Exact page two content here.",
        ]
    )
    probe_path = tmp_path / "probe.pdf"
    probe_path.write_bytes(pdf_bytes)
    probe_result = PyMuPDFExtractor().extract_pages(probe_path)

    exact_page_max = max(page.char_count for page in probe_result.pages)
    exact_total = probe_result.total_char_count
    assert exact_total > exact_page_max

    with _make_limited_client(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_pdf_pages=2,
        max_pdf_page_chars=exact_page_max,
        max_pdf_extracted_chars=exact_total,
    ) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("exact_chars.pdf", pdf_bytes, "application/pdf")},
        )

    assert resp.status_code == 201
    assert resp.json()["status"] == "completed"
    assert resp.json()["page_count"] == 2
    with session_factory() as session:
        pages = session.scalars(select(DocumentPage)).all()
        assert len(pages) == 2
        assert sum(p.char_count for p in pages) == exact_total


def test_extractor_aborts_incrementally_without_reading_remaining_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pages_read: list[int] = []

    class _FakePage:
        def __init__(self, page_number: int, text: str) -> None:
            self._page_number = page_number
            self._text = text

        def get_text(self, _mode: str = "text") -> str:
            pages_read.append(self._page_number)
            return self._text

    class _FakePdfDoc:
        is_pdf = True
        needs_pass = False
        page_count = 10

        def __enter__(self) -> _FakePdfDoc:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def __iter__(self):
            for idx in range(1, 11):
                yield _FakePage(idx, "A" * 30)

    monkeypatch.setattr(pymupdf, "open", lambda *_a, **_kw: _FakePdfDoc())

    # Total cap = 50 -> page 1 (30 chars OK), page 2 (60 > 50 -> immediate stop!)
    extractor = PyMuPDFExtractor(max_pages=10, max_page_chars=40, max_total_chars=50)
    with pytest.raises(DocumentLimitExceededError) as exc_info:
        extractor.extract_pages(tmp_path / "synthetic.pdf")

    assert exc_info.value.limit_name == "max_pdf_extracted_chars"
    assert exc_info.value.page_number == 2
    # Pages 3 through 10 must never be extracted!
    assert pages_read == [1, 2]


def test_extractor_constructor_and_dependency_wiring() -> None:
    with pytest.raises(ValueError, match="max_pages"):
        PyMuPDFExtractor(max_pages=0)
    with pytest.raises(ValueError, match="max_pages"):
        PyMuPDFExtractor(max_pages=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_page_chars"):
        PyMuPDFExtractor(max_page_chars=0)
    with pytest.raises(ValueError, match="max_total_chars"):
        PyMuPDFExtractor(max_page_chars=100, max_total_chars=99)

    custom_settings = Settings(
        _env_file=None,
        max_pdf_pages=25,
        max_pdf_page_chars=10_000,
        max_pdf_extracted_chars=50_000,
    )
    service = get_document_ingestion_service(custom_settings)
    assert service._extractor.max_pages == 25
    assert service._extractor.max_page_chars == 10_000
    assert service._extractor.max_total_chars == 50_000

    # OpenAPI 422 response documents configured content limits
    openapi = create_app(settings=custom_settings).openapi()
    desc_422 = openapi["paths"]["/api/v1/documents/upload"]["post"]["responses"]["422"]["description"]
    assert "limits" in desc_422.lower()


# --- Priority 3: Safe stored-PDF cleanup after failed ingestion tests ---


@pytest.mark.parametrize(
    "extraction_exc, expected_exc_type",
    [
        (PDFExtractionError("Corrupted stream during extraction."), PDFExtractionError),
        (InvalidDocumentError("Malformed page tree during extraction."), InvalidDocumentError),
        (RuntimeError("unexpected C parser crash"), PDFExtractionError),
    ],
)
def test_extraction_and_unexpected_failures_mark_failed_and_delete_stored_pdf(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
    extraction_exc: Exception,
    expected_exc_type: type[Exception],
) -> None:
    pdf_bytes = _build_pdf_bytes(["Valid structure, fails during extraction"])
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    extractor = PyMuPDFExtractor()
    extractor.extract_pages = MagicMock(side_effect=extraction_exc)  # type: ignore[method-assign]
    service = DocumentIngestionService(storage=storage, extractor=extractor)

    with session_factory() as session:
        with pytest.raises(expected_exc_type):
            service.ingest_pdf(session, io.BytesIO(pdf_bytes), "extract_fail.pdf")

    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        docs = session.scalars(select(Document)).all()
        assert len(docs) == 1
        assert docs[0].status is DocumentStatus.FAILED
        assert docs[0].storage_path.startswith("data/uploads/")
        assert docs[0].error_message is not None
        assert session.scalars(select(DocumentPage)).all() == []


def test_processing_transition_failure_marks_failed_and_deletes_pdf_when_possible(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Processing transition failure test"])
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    with session_factory() as session:
        real_commit = session.commit
        commit_count = 0

        def fail_second_commit_only() -> None:
            nonlocal commit_count
            commit_count += 1
            # Commit 1 = PENDING succeeds, Commit 2 = PROCESSING fails, Commit 3 = FAILED succeeds
            if commit_count == 2:
                raise OperationalError("UPDATE documents", {}, Exception("transient lock"))
            real_commit()

        session.commit = fail_second_commit_only  # type: ignore[method-assign]
        with pytest.raises(DocumentPersistenceError):
            service.ingest_pdf(session, io.BytesIO(pdf_bytes), "proc_fail.pdf")

    assert list(upload_dir.glob("*")) == []
    with session_factory() as session:
        docs = session.scalars(select(Document)).all()
        assert len(docs) == 1
        assert docs[0].status is DocumentStatus.FAILED
        assert docs[0].storage_path.startswith("data/uploads/")
        assert docs[0].error_message == "Failed to update document processing status."


def test_stored_pdf_is_retained_if_marking_document_failed_cannot_be_persisted(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes([None, None])  # Triggers NoExtractableTextError
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    with session_factory() as session:
        real_commit = session.commit
        commit_count = 0

        def fail_on_failed_status_commit() -> None:
            nonlocal commit_count
            commit_count += 1
            # Commit 1 = PENDING, Commit 2 = PROCESSING, Commit 3 = FAILED (fails!)
            if commit_count >= 3:
                raise OperationalError("UPDATE documents", {}, Exception("db unavailable"))
            real_commit()

        session.commit = fail_on_failed_status_commit  # type: ignore[method-assign]
        with pytest.raises(NoExtractableTextError):
            service.ingest_pdf(session, io.BytesIO(pdf_bytes), "keep_on_db_fail.pdf")

    # Because FAILED status could not be committed, the stored PDF MUST be retained!
    stored_files = list(upload_dir.glob("*.pdf"))
    assert len(stored_files) == 1
    with session_factory() as session:
        docs = session.scalars(select(Document)).all()
        assert len(docs) == 1
        assert docs[0].status is DocumentStatus.PROCESSING
        assert docs[0].stored_filename == stored_files[0].name


def test_filesystem_cleanup_error_does_not_mask_original_ingestion_exception(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
) -> None:
    pdf_bytes = _build_pdf_bytes([None])  # Triggers NoExtractableTextError
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=1024 * 1024,
        project_root=upload_dir.parents[1],
    )
    storage.delete_file = MagicMock(  # type: ignore[method-assign]
        side_effect=PermissionError("simulated locked file during delete")
    )
    service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    with session_factory() as session:
        with pytest.raises(NoExtractableTextError) as exc_info:
            service.ingest_pdf(session, io.BytesIO(pdf_bytes), "delete_fail.pdf")

    # Original NoExtractableTextError was preserved (not masked by PermissionError)
    assert exc_info.value.document_id is not None
    storage.delete_file.assert_called_once()
    with session_factory() as session:
        doc = session.get(Document, exc_info.value.document_id)
        assert doc is not None
        assert doc.status is DocumentStatus.FAILED
        assert doc.storage_path.startswith("data/uploads/")
