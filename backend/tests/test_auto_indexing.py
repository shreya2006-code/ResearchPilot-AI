"""Offline API tests for optional automatic document indexing after PDF upload."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Generator, Sequence
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import (
    get_document_indexing_service,
    get_document_ingestion_service,
    get_document_management_service,
)
from app.core.database import get_db, get_metadata
from app.main import create_app
from app.models import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.chunker import TokenAwareChunker
from app.rag.embeddings import EmbeddingGenerationError
from app.services.document_indexing import DocumentIndexingService
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_management import DocumentManagementService
from app.services.exceptions import DocumentIndexingError
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

_WORD_RE = re.compile(r"\S+")


class _MockTokenizer:
    def __init__(self) -> None:
        self.used = False

    def count_tokens(self, text: str) -> int:
        self.used = True
        return len(_WORD_RE.findall(text))

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> list[tuple[str, int, int]]:
        self.used = True
        matches = list(_WORD_RE.finditer(text))
        slices: list[tuple[str, int, int]] = []
        for idx in range(0, len(matches), max_tokens):
            window = matches[idx : idx + max_tokens]
            start = window[0].start()
            end = window[-1].end()
            slices.append((text[start:end], start, end))
        return slices

    def tail_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> tuple[str, int, int] | None:
        self.used = True
        matches = list(_WORD_RE.finditer(text))
        if not matches:
            return None
        window = matches[-max_tokens:]
        return (
            text[window[0].start() : window[-1].end()],
            window[0].start(),
            window[-1].end(),
        )


class _FakeEmbeddingProvider:
    def __init__(self, *, error: Exception | None = None) -> None:
        self._model_name = "BAAI/bge-small-en-v1.5"
        self._dimension = EMBEDDING_DIMENSION
        self.error = error
        self.embed_call_count = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_call_count += 1
        if self.error is not None:
            raise self.error
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts):
            vec = [0.0] * self._dimension
            vec[idx % self._dimension] = float(len(text))
            vec[(idx + 1) % self._dimension] = 1.0
            norm = math.sqrt(sum(v * v for v in vec))
            vectors.append([v / norm for v in vec])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def _build_pdf_bytes(pages: list[str | None]) -> bytes:
    pdf = pymupdf.open()
    try:
        for content in pages:
            page = pdf.new_page()
            if content:
                page.insert_text((72, 72), content)
        return pdf.tobytes()
    finally:
        pdf.close()


@pytest.fixture
def isolated_engine() -> Generator[Engine, None, None]:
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


def _build_test_app(
    session_factory: sessionmaker[Session],
    upload_dir: Path,
    *,
    indexing_service: DocumentIndexingService,
):
    app = create_app()
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=25 * 1024 * 1024,
        chunk_size_bytes=64 * 1024,
    )
    ingestion_service = DocumentIngestionService(
        storage=storage,
        extractor=PyMuPDFExtractor(),
    )
    management_service = DocumentManagementService(storage=storage)

    def override_get_db() -> Generator[Session, None, None]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = lambda: ingestion_service
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_document_management_service] = lambda: management_service
    return app


def test_default_upload_skips_indexing_and_never_touches_models(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    tokenizer = _MockTokenizer()
    embedder = _FakeEmbeddingProvider(
        error=AssertionError("Embedding provider must not be called when auto_index=false")
    )
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(tokenizer, target_tokens=30, max_tokens=40, overlap_tokens=5),
        embedding_provider=embedder,
    )
    app = _build_test_app(session_factory, tmp_path, indexing_service=indexing_service)
    pdf_bytes = _build_pdf_bytes(["Attention mechanisms enable sequence modeling."])

    with TestClient(app) as client:
        resp_default = client.post(
            "/api/v1/documents/upload",
            files={"file": ("default_upload.pdf", pdf_bytes, "application/pdf")},
        )
        pdf_bytes_2 = _build_pdf_bytes(["Second distinct paper uploaded with explicit false."])
        resp_false = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "false"},
            files={"file": ("explicit_false.pdf", pdf_bytes_2, "application/pdf")},
        )

    for resp in (resp_default, resp_false):
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "completed"
        assert body["is_indexed"] is False
        assert body["indexing_status"] == "skipped"
        assert body["chunk_count"] == 0
        assert body["total_tokens"] == 0
        assert body["embedding_model"] is None
        assert body["indexing_error"] is None

    assert tokenizer.used is False
    assert embedder.embed_call_count == 0
    with session_factory() as session:
        assert session.scalars(select(DocumentChunk)).all() == []


def test_auto_index_true_indexes_document_and_matches_get_document_detail(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    tokenizer = _MockTokenizer()
    embedder = _FakeEmbeddingProvider()
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(tokenizer, target_tokens=20, max_tokens=30, overlap_tokens=5),
        embedding_provider=embedder,
    )
    app = _build_test_app(session_factory, tmp_path, indexing_service=indexing_service)
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one introduces FlashAttention with IO-aware tiling across SRAM blocks.",
            "Page two reports wall-clock speedups on long transformer sequences.",
        ]
    )

    with TestClient(app) as client:
        upload_resp = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("flash_attention.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201
        upload_body = upload_resp.json()
        doc_id = upload_body["id"]

        detail_resp = client.get(f"/api/v1/documents/{doc_id}")
        assert detail_resp.status_code == 200
        detail_body = detail_resp.json()

    assert upload_body["status"] == "completed"
    assert upload_body["page_count"] == 2
    assert upload_body["is_indexed"] is True
    assert upload_body["indexing_status"] == "indexed"
    assert upload_body["chunk_count"] >= 1
    assert upload_body["total_tokens"] > 0
    assert upload_body["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert upload_body["indexing_error"] is None
    assert str(tmp_path) not in upload_resp.text

    # Upload response agrees with GET /api/v1/documents/{id}
    assert detail_body["status"] == upload_body["status"]
    assert detail_body["is_indexed"] == upload_body["is_indexed"]
    assert detail_body["chunk_count"] == upload_body["chunk_count"]
    assert detail_body["total_tokens"] == upload_body["total_tokens"]
    assert detail_body["embedding_model"] == upload_body["embedding_model"]

    assert tokenizer.used is True
    assert embedder.embed_call_count == 1
    with session_factory() as session:
        doc_uuid = uuid.UUID(doc_id)
        chunks = session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == doc_uuid)
        ).all()
        spans = session.scalars(select(DocumentChunkPage)).all()
        assert len(chunks) == upload_body["chunk_count"]
        assert len(spans) >= len(chunks)


def test_auto_index_failure_preserves_document_and_pdf_allows_manual_retry_and_sanitizes_errors(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_detail = f"secret-model-token-999 at {tmp_path / 'internal.bin'}"
    tokenizer = _MockTokenizer()
    embedder = _FakeEmbeddingProvider(error=EmbeddingGenerationError(secret_detail))
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(tokenizer, target_tokens=20, max_tokens=30, overlap_tokens=5),
        embedding_provider=embedder,
    )
    app = _build_test_app(session_factory, tmp_path, indexing_service=indexing_service)
    pdf_bytes = _build_pdf_bytes(["Important paper text preserved even when indexing fails."])

    with caplog.at_level("WARNING", logger="app.api.documents"):
        with TestClient(app) as client:
            upload_resp = client.post(
                "/api/v1/documents/upload",
                params={"auto_index": "true"},
                files={"file": ("retryable_paper.pdf", pdf_bytes, "application/pdf")},
            )

            assert upload_resp.status_code == 201
            body = upload_resp.json()
            doc_id = body["id"]

            assert body["status"] == "completed"
            assert body["page_count"] == 1
            assert body["is_indexed"] is False
            assert body["indexing_status"] == "failed"
            assert body["chunk_count"] == 0
            assert body["total_tokens"] == 0
            assert body["embedding_model"] is None
            assert body["indexing_error"] is not None
            assert f"/api/v1/documents/{doc_id}/index" in body["indexing_error"]

            # No sensitive details or filesystem paths leaked in response or logs
            assert "secret-model-token-999" not in upload_resp.text
            assert str(tmp_path) not in upload_resp.text
            assert "secret-model-token-999" not in caplog.text
            assert str(tmp_path) not in caplog.text
            assert "DocumentIndexingError" in caplog.text

            # Uploaded PDF, COMPLETED document, and extracted pages remain intact
            stored_pdfs = list(tmp_path.glob("*.pdf"))
            assert len(stored_pdfs) == 1
            assert stored_pdfs[0].read_bytes() == pdf_bytes

            with session_factory() as session:
                doc = session.get(Document, uuid.UUID(doc_id))
                assert doc is not None
                assert doc.status is DocumentStatus.COMPLETED
                assert doc.error_message is None
                pages = session.scalars(
                    select(DocumentPage).where(DocumentPage.document_id == doc.id)
                ).all()
                assert len(pages) == 1
                assert session.scalars(select(DocumentChunk)).all() == []

            # Manual retry via POST /api/v1/documents/{id}/index now succeeds
            embedder.error = None
            retry_resp = client.post(f"/api/v1/documents/{doc_id}/index")
            assert retry_resp.status_code == 200
            retry_body = retry_resp.json()
            assert retry_body["status"] == "indexed"
            assert retry_body["chunk_count"] >= 1
            assert retry_body["reindexed"] is False

            detail_after = client.get(f"/api/v1/documents/{doc_id}")
            assert detail_after.status_code == 200
            assert detail_after.json()["is_indexed"] is True
            assert detail_after.json()["chunk_count"] == retry_body["chunk_count"]


def test_auto_index_never_runs_on_duplicate_or_invalid_upload_or_bad_query_param(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    tokenizer = _MockTokenizer()
    embedder = _FakeEmbeddingProvider()
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(tokenizer, target_tokens=20, max_tokens=30, overlap_tokens=5),
        embedding_provider=embedder,
    )
    app = _build_test_app(session_factory, tmp_path, indexing_service=indexing_service)
    pdf_bytes = _build_pdf_bytes(["Unique paper text for duplicate testing."])

    with TestClient(app) as client:
        # 1. Invalid auto_index query parameter -> 422 before ingestion/indexing
        bad_param = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "notabool"},
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert bad_param.status_code == 422
        assert embedder.embed_call_count == 0
        assert list(tmp_path.glob("*")) == []

        # 2. Invalid PDF with auto_index=true -> 400 and indexing never invoked
        bad_pdf = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
        )
        assert bad_pdf.status_code == 400
        assert bad_pdf.json()["error_code"] == "invalid_document"
        assert embedder.embed_call_count == 0

        # 3. Initial upload without auto_index, then duplicate upload WITH auto_index=true
        first = client.post(
            "/api/v1/documents/upload",
            files={"file": ("original.pdf", pdf_bytes, "application/pdf")},
        )
        assert first.status_code == 201
        first_id = first.json()["id"]
        assert embedder.embed_call_count == 0

        dup = client.post(
            "/api/v1/documents/upload",
            params={"auto_index": "true"},
            files={"file": ("duplicate.pdf", pdf_bytes, "application/pdf")},
        )
        assert dup.status_code == 409
        assert dup.json()["error_code"] == "duplicate_document"
        assert dup.json()["document_id"] == first_id
        assert embedder.embed_call_count == 0


def test_auto_index_handles_unexpected_indexing_error_safely_after_db_rollback(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_msg = "postgresql://user:super-secret-pw@localhost/db"

    class _RollbackFailingIndexingService:
        def index_document(self, session: Session, document_id: uuid.UUID, *, force_reindex: bool = False):
            # Simulate SQLAlchemy rollback expiring session-attached ORM objects
            session.rollback()
            raise DocumentIndexingError(secret_msg)

    app = _build_test_app(
        session_factory,
        tmp_path,
        indexing_service=_RollbackFailingIndexingService(),  # type: ignore[arg-type]
    )
    pdf_bytes = _build_pdf_bytes(["Paper text testing rollback-safe upload response."])

    with caplog.at_level("WARNING", logger="app.api.documents"):
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/documents/upload",
                params={"auto_index": "true"},
                files={"file": ("rollback_safe.pdf", pdf_bytes, "application/pdf")},
            )

    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "completed"
    assert body["is_indexed"] is False
    assert body["indexing_status"] == "failed"
    assert body["chunk_count"] == 0
    assert body["total_tokens"] == 0
    assert body["embedding_model"] is None
    assert "super-secret-pw" not in resp.text
    assert "super-secret-pw" not in caplog.text
    assert "DocumentIndexingError" in caplog.text
