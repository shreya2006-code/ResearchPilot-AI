"""Security tests for Priority 1: pre-multipart ASGI upload body size limits."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.formparsers import MultiPartParser

from app.api.documents import get_document_ingestion_service
from app.api.retrieval import get_hybrid_retrieval_service
from app.core.config import Settings, get_settings
from app.core.database import get_db, get_metadata
from app.core.middleware import UploadSizeLimitMiddleware
from app.main import create_app
from app.models import Document
from app.services.document_ingestion import DocumentIngestionService
from app.services.hybrid_retrieval import HybridRetrievalService
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService


def _build_pdf_of_exact_size(target_size: int, text: str = "Boundary test PDF") -> bytes:
    """Create a valid PyMuPDF document padded with a trailing PDF comment to exact byte length."""
    pdf = pymupdf.open()
    try:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
        base_bytes = pdf.tobytes()
    finally:
        pdf.close()

    if len(base_bytes) > target_size:
        raise ValueError(
            f"Base PDF ({len(base_bytes)} bytes) already exceeds target_size ({target_size})."
        )
    if len(base_bytes) == target_size:
        return base_bytes

    padding_needed = target_size - len(base_bytes)
    if padding_needed == 1:
        return base_bytes + b"\n"
    if padding_needed == 2:
        return base_bytes + b"\n%"
    return base_bytes + b"\n%" + (b"0" * (padding_needed - 2))


def _build_multipart_payload(
    *,
    boundary: str,
    file_bytes: bytes,
    filename: str = "paper.pdf",
    extra_fields: dict[str, str] | None = None,
) -> bytes:
    parts: list[bytes] = []
    if extra_fields:
        for name, value in extra_fields.items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n".encode("utf-8")
            )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/pdf\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts)


async def _run_raw_asgi_request(
    app: Any,
    *,
    method: str = "POST",
    path: str = "/api/v1/documents/upload",
    headers: list[tuple[bytes, bytes]],
    body_chunks: list[bytes],
) -> tuple[int, dict[str, Any], int]:
    """Invoke an ASGI app directly with explicit raw headers and streamed chunks."""
    chunks_consumed = 0
    chunk_iter = iter(body_chunks)
    status_code: int | None = None
    response_body = bytearray()

    async def receive() -> dict[str, Any]:
        nonlocal chunks_consumed
        try:
            chunk = next(chunk_iter)
            chunks_consumed += 1
            return {
                "type": "http.request",
                "body": chunk,
                "more_body": chunks_consumed < len(body_chunks),
            }
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            response_body.extend(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    await app(scope, receive, send)
    assert status_code is not None
    parsed = json.loads(response_body.decode("utf-8")) if response_body else {}
    return status_code, parsed, chunks_consumed


@pytest.fixture
def isolated_engine() -> Generator[Engine, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record) -> None:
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


def _make_configured_app(
    *,
    session_factory: sessionmaker[Session],
    upload_dir: Path,
    max_upload_size_bytes: int,
    upload_multipart_overhead_bytes: int = 1024,
) -> tuple[Any, Settings]:
    settings = Settings(
        _env_file=None,
        upload_dir=upload_dir,
        max_upload_size_bytes=max_upload_size_bytes,
        upload_chunk_size_bytes=1024,
        upload_multipart_overhead_bytes=upload_multipart_overhead_bytes,
    )
    app = create_app(settings=settings)

    def override_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def override_ingestion_service() -> DocumentIngestionService:
        storage = PDFStorageService(
            upload_dir=upload_dir,
            max_upload_size_bytes=settings.max_upload_size_bytes,
            chunk_size_bytes=settings.upload_chunk_size_bytes,
            project_root=upload_dir.parents[1],
        )
        return DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = override_ingestion_service
    return app, settings


# --- 1. Configuration & middleware constructor tests ---


def test_upload_multipart_overhead_settings_defaults_and_validation() -> None:
    defaults = Settings(_env_file=None)
    assert defaults.max_upload_size_bytes == 25 * 1024 * 1024
    assert defaults.upload_multipart_overhead_bytes == 64 * 1024
    assert defaults.max_upload_request_bytes == (25 * 1024 * 1024) + (64 * 1024)
    assert defaults.max_pdf_pages == 500
    assert defaults.max_pdf_page_chars == 200_000
    assert defaults.max_pdf_extracted_chars == 5_000_000

    with pytest.raises(ValidationError):
        Settings(_env_file=None, upload_multipart_overhead_bytes=1023)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, upload_multipart_overhead_bytes=(1024 * 1024) + 1)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_pdf_pages=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_pdf_page_chars=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_pdf_extracted_chars=0)
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            max_pdf_page_chars=10_000,
            max_pdf_extracted_chars=9_999,
        )

    dummy_app: Any = lambda *_args: None
    with pytest.raises(ValueError, match="max_body_bytes"):
        UploadSizeLimitMiddleware(dummy_app, max_body_bytes=0)
    with pytest.raises(ValueError, match="max_body_bytes"):
        UploadSizeLimitMiddleware(dummy_app, max_body_bytes=True)  # type: ignore[arg-type]


# --- 2. Oversized Content-Length fast rejection before multipart parsing ---


def test_oversized_content_length_rejected_before_multipart_parsing(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    app, settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=4096,
        upload_multipart_overhead_bytes=1024,
    )
    assert settings.max_upload_request_bytes == 5120

    multipart_called = False
    ingest_called = False

    async def fail_if_multipart_called(self: Any) -> Any:
        nonlocal multipart_called
        multipart_called = True
        raise AssertionError("MultiPartParser.parse() must not be invoked.")

    def fail_if_ingest_called(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal ingest_called
        ingest_called = True
        raise AssertionError("ingest_pdf() must not be invoked.")

    monkeypatch.setattr(MultiPartParser, "parse", fail_if_multipart_called)
    monkeypatch.setattr(DocumentIngestionService, "ingest_pdf", fail_if_ingest_called)

    # Raw ASGI request with Content-Length = 5121 (> 5120)
    status_code, body, chunks_consumed = asyncio.run(
        _run_raw_asgi_request(
            app,
            headers=[
                (b"content-type", b"multipart/form-data; boundary=BOUND"),
                (b"content-length", str(settings.max_upload_request_bytes + 1).encode("ascii")),
            ],
            body_chunks=[b"x" * 2048, b"y" * 4096],
        )
    )

    assert status_code == 413
    assert body["error_code"] == "file_too_large"
    assert "5120" in body["detail"]
    assert chunks_consumed == 0  # Rejected before reading a single body chunk!
    assert multipart_called is False
    assert ingest_called is False
    assert not upload_dir.exists() or list(upload_dir.glob("*")) == []
    with session_factory() as session:
        assert session.scalars(select(Document)).all() == []


# --- 3. Oversized streamed body WITHOUT Content-Length (chunked encoding) ---


def test_oversized_streamed_body_without_content_length_aborts_incrementally_and_closes_temp_files(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    app, settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=2048,
        upload_multipart_overhead_bytes=1024,
    )
    assert settings.max_upload_request_bytes == 3072

    # Force Starlette to spill to a real OS temp file at 512 bytes so we verify
    # temp-file cleanup when the middleware aborts mid-stream.
    monkeypatch.setattr(MultiPartParser, "spool_max_size", 512)

    opened_tempfiles: list[Any] = []
    import starlette.formparsers as sf

    real_spooled = sf.SpooledTemporaryFile

    def tracking_spooled(*args: Any, **kwargs: Any) -> Any:
        tf = real_spooled(*args, **kwargs)
        opened_tempfiles.append(tf)
        return tf

    monkeypatch.setattr(sf, "SpooledTemporaryFile", tracking_spooled)

    ingest_called = False

    def fail_if_ingest_called(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal ingest_called
        ingest_called = True
        raise AssertionError("ingest_pdf() must not be invoked.")

    monkeypatch.setattr(DocumentIngestionService, "ingest_pdf", fail_if_ingest_called)

    boundary = "STREAMBOUNDARY"
    raw_multipart = _build_multipart_payload(
        boundary=boundary,
        file_bytes=b"%PDF-1.7\n" + (b"A" * 10_000),
    )
    # Split into 1024-byte chunks (total ~10 KB across 10+ chunks), NO Content-Length header
    chunks = [raw_multipart[i : i + 1024] for i in range(0, len(raw_multipart), 1024)]
    assert len(chunks) >= 10

    status_code, body, chunks_consumed = asyncio.run(
        _run_raw_asgi_request(
            app,
            headers=[
                (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                (b"transfer-encoding", b"chunked"),
            ],
            body_chunks=chunks,
        )
    )

    assert status_code == 413
    assert body["error_code"] == "file_too_large"
    # Aborted on chunk 4 (4 * 1024 = 4096 > 3072), never consuming the remaining 6+ chunks!
    assert chunks_consumed == 4
    assert ingest_called is False
    # Every spooled temporary file opened during streaming must be closed & removed.
    assert len(opened_tempfiles) >= 1
    assert all(tf.closed for tf in opened_tempfiles)
    assert not upload_dir.exists() or list(upload_dir.glob("*")) == []


def test_spoofed_small_content_length_still_aborts_on_streamed_bytes(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    app, _settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=2048,
        upload_multipart_overhead_bytes=1024,
    )
    boundary = "SPOOFBOUND"
    raw_multipart = _build_multipart_payload(
        boundary=boundary,
        file_bytes=b"%PDF-1.7\n" + (b"Z" * 6000),
    )
    chunks = [raw_multipart[i : i + 1024] for i in range(0, len(raw_multipart), 1024)]

    # Client lies with Content-Length: 500 while streaming >6 KB
    status_code, body, chunks_consumed = asyncio.run(
        _run_raw_asgi_request(
            app,
            headers=[
                (b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii")),
                (b"content-length", b"500"),
            ],
            body_chunks=chunks,
        )
    )

    assert status_code == 413
    assert body["error_code"] == "file_too_large"
    assert chunks_consumed == 4
    assert not upload_dir.exists() or list(upload_dir.glob("*")) == []


# --- 4. Malformed, negative, and conflicting Content-Length headers ---


@pytest.mark.parametrize(
    "cl_headers",
    [
        [(b"content-length", b"-1")],
        [(b"content-length", b"-1024")],
        [(b"content-length", b"abc")],
        [(b"content-length", b"")],
        [(b"content-length", b"+100")],
        [(b"content-length", b"1_000")],
        [(b"content-length", b"12.5")],
        [(b"content-length", b"\xff")],
        [(b"content-length", b"100"), (b"content-length", b"200")],
    ],
)
def test_malformed_negative_and_conflicting_content_length_returns_400(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cl_headers: list[tuple[bytes, bytes]],
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    app, _settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=4096,
        upload_multipart_overhead_bytes=1024,
    )

    async def fail_if_multipart_called(self: Any) -> Any:
        raise AssertionError("MultiPartParser.parse() must not be invoked.")

    monkeypatch.setattr(MultiPartParser, "parse", fail_if_multipart_called)

    status_code, body, chunks_consumed = asyncio.run(
        _run_raw_asgi_request(
            app,
            headers=[(b"content-type", b"multipart/form-data; boundary=B"), *cl_headers],
            body_chunks=[b"ignored"],
        )
    )

    assert status_code == 400
    assert body == {
        "detail": "Invalid Content-Length header.",
        "error_code": "invalid_request",
    }
    assert chunks_consumed == 0
    assert not upload_dir.exists() or list(upload_dir.glob("*")) == []


# --- 5. Exact file-size boundary with multipart overhead & defense-in-depth ---


def test_valid_pdf_at_exact_file_size_limit_succeeds_and_plus_one_byte_fails_in_storage(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    exact_limit = 4096
    app, _settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=exact_limit,
        upload_multipart_overhead_bytes=1024,
    )

    # 1. Valid PDF of EXACTLY 4096 bytes -> raw HTTP body > 4096 (due to multipart headers),
    #    within 4096 + 1024 = 5120 -> MUST succeed (201)!
    exact_pdf = _build_pdf_of_exact_size(exact_limit)
    assert len(exact_pdf) == exact_limit

    with TestClient(app) as client:
        ok_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("exact_limit.pdf", exact_pdf, "application/pdf")},
        )
        assert ok_resp.status_code == 201
        assert ok_resp.json()["file_size_bytes"] == exact_limit

        # 2. PDF of 4097 bytes (1 byte over max_upload_size_bytes, still inside 5120 HTTP cap)
        #    -> defense-in-depth PDFStorageService.store_stream() still rejects with 413!
        plus_one_pdf = _build_pdf_of_exact_size(exact_limit + 1, text="One byte too big")
        assert len(plus_one_pdf) == exact_limit + 1
        too_big_resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("plus_one.pdf", plus_one_pdf, "application/pdf")},
        )
        assert too_big_resp.status_code == 413
        assert too_big_resp.json()["error_code"] == "file_too_large"

    # Only the valid exact-limit PDF exists on disk.
    assert len(list(upload_dir.glob("*.pdf"))) == 1
    assert list(upload_dir.glob("*.tmp")) == []


# --- 6. Oversized multipart form fields ---


def test_oversized_multipart_form_fields_rejected_before_parsing(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    app, _settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=2048,
        upload_multipart_overhead_bytes=1024,
    )

    async def fail_if_multipart_called(self: Any) -> Any:
        raise AssertionError("MultiPartParser.parse() must not be invoked.")

    monkeypatch.setattr(MultiPartParser, "parse", fail_if_multipart_called)

    small_pdf = _build_pdf_of_exact_size(1500)
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            data={"extra_padding": "P" * 4000},
            files={"file": ("small.pdf", small_pdf, "application/pdf")},
        )

    assert resp.status_code == 413
    assert resp.json()["error_code"] == "file_too_large"
    assert not upload_dir.exists() or list(upload_dir.glob("*")) == []


# --- 7. Non-upload routes (health & retrieval) remain completely unaffected ---


def test_health_and_retrieval_routes_are_unaffected_by_upload_middleware(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "data" / "uploads"
    # Tiny upload cap (1024 + 1024 = 2048 bytes) should NOT interfere with /health or /retrieval/search
    app, _settings = _make_configured_app(
        session_factory=session_factory,
        upload_dir=upload_dir,
        max_upload_size_bytes=1024,
        upload_multipart_overhead_bytes=1024,
    )

    class _EmptyRetriever:
        def search(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return []

    app.dependency_overrides[get_hybrid_retrieval_service] = lambda: HybridRetrievalService(
        semantic_retriever=_EmptyRetriever(),
        bm25_retriever=_EmptyRetriever(),
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        # Send a valid retrieval payload (> 2048 bytes via a list of UUIDs) to prove
        # UploadSizeLimitMiddleware only applies to POST /api/v1/documents/upload.
        large_doc_ids = [str(uuid.uuid4()) for _ in range(80)]
        retrieval_resp = client.post(
            "/api/v1/retrieval/search",
            json={"query": "transformer attention", "document_ids": large_doc_ids},
        )
        assert retrieval_resp.status_code == 200
        assert retrieval_resp.json()["total_results"] == 0

    app.dependency_overrides.clear()
