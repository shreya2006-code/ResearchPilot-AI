"""Unit and API tests for DocumentIndexingService and POST /api/v1/documents/{id}/index."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Generator, Sequence
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import (
    get_document_indexing_service,
    get_document_ingestion_service,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db, get_metadata
from app.main import create_app
from app.models import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentStatus,
)
from app.rag.chunker import TokenAwareChunker
from app.rag.embeddings import EmbeddingGenerationError
from app.services.document_indexing import DocumentIndexingService
from app.services.document_ingestion import DocumentIngestionService
from app.services.exceptions import DocumentIndexingError
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

_WORD_RE = re.compile(r"\S+")


class MockTokenizer:
    def count_tokens(self, text: str) -> int:
        return len(_WORD_RE.findall(text))

    def split_by_tokens(
        self,
        text: str,
        max_tokens: int,
    ) -> list[tuple[str, int, int]]:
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
        matches = list(_WORD_RE.finditer(text))
        if not matches:
            return None
        window = matches[-max_tokens:]
        return (text[window[0].start() : window[-1].end()], window[0].start(), window[-1].end())


class FakeEmbeddingProvider:
    def __init__(self, *, should_fail: bool = False) -> None:
        self._model_name = "BAAI/bge-small-en-v1.5"
        self._dimension = EMBEDDING_DIMENSION
        self.should_fail = should_fail
        self.embed_call_count = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.embed_call_count += 1
        if self.should_fail:
            raise EmbeddingGenerationError("Simulated inference error")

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


@pytest.fixture
def fake_embedder() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def api_client(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    fake_embedder: FakeEmbeddingProvider,
) -> Generator[TestClient, None, None]:
    upload_dir = tmp_path / "data" / "uploads"
    app = create_app()
    test_settings = Settings(
        _env_file=None,
        upload_dir=upload_dir,
        max_upload_size_bytes=512 * 1024,
    )

    def override_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def override_ingestion() -> DocumentIngestionService:
        storage = PDFStorageService(
            upload_dir=upload_dir,
            max_upload_size_bytes=test_settings.max_upload_size_bytes,
            project_root=tmp_path,
        )
        return DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())

    def override_indexing() -> DocumentIndexingService:
        chunker = TokenAwareChunker(
            MockTokenizer(),
            target_tokens=16,
            max_tokens=24,
            overlap_tokens=4,
        )
        return DocumentIndexingService(
            chunker=chunker,
            embedding_provider=fake_embedder,
        )

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = override_ingestion
    app.dependency_overrides[get_document_indexing_service] = override_indexing

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_upload_does_not_generate_chunks_or_embeddings_and_index_endpoint_succeeds(
    api_client: TestClient,
    session_factory: sessionmaker[Session],
    fake_embedder: FakeEmbeddingProvider,
) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one introduces dense retrieval over scientific papers.",
            None,  # Blank page must NOT be cited
            "Page three evaluates recall and precision across citations.",
        ]
    )

    upload_resp = api_client.post(
        "/api/v1/documents/upload",
        files={"file": ("retrieval_paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["id"]

    # Confirm upload did NOT invoke embeddings or create chunks
    assert fake_embedder.embed_call_count == 0
    with session_factory() as session:
        assert session.scalars(select(DocumentChunk)).all() == []

    # Trigger indexing explicitly via POST /api/v1/documents/{document_id}/index
    index_resp = api_client.post(f"/api/v1/documents/{doc_id}/index")
    assert index_resp.status_code == 200
    body = index_resp.json()
    assert body["document_id"] == doc_id
    assert body["status"] == "indexed"
    assert body["chunk_count"] >= 1
    assert body["total_tokens"] > 0
    assert body["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert body["embedding_dimension"] == 384
    assert body["reindexed"] is False
    assert fake_embedder.embed_call_count == 1

    with session_factory() as session:
        chunks = session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == uuid.UUID(doc_id))
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert len(chunks) == body["chunk_count"]
        cited_pages: set[int] = set()
        for chunk in chunks:
            assert len(chunk.embedding or []) == 384
            assert chunk.embedding_model == "BAAI/bge-small-en-v1.5"
            for span in chunk.page_spans:
                cited_pages.add(span.page_number)
                assert span.char_end > span.char_start
        # Blank page 2 must NEVER be cited
        assert 2 not in cited_pages
        assert cited_pages == {1, 3}


def test_index_endpoint_is_idempotent_and_supports_force_reindex(
    api_client: TestClient,
    session_factory: sessionmaker[Session],
    fake_embedder: FakeEmbeddingProvider,
) -> None:
    pdf_bytes = _build_pdf_bytes(["First section text. Second section text."])
    doc_id = api_client.post(
        "/api/v1/documents/upload",
        files={"file": ("idempotent.pdf", pdf_bytes, "application/pdf")},
    ).json()["id"]

    first_resp = api_client.post(f"/api/v1/documents/{doc_id}/index")
    assert first_resp.status_code == 200
    assert first_resp.json()["reindexed"] is False
    assert fake_embedder.embed_call_count == 1

    with session_factory() as session:
        original_chunk_ids = [
            chunk.id for chunk in session.scalars(select(DocumentChunk)).all()
        ]

    # Re-running without force_reindex returns existing summary without re-embedding
    second_resp = api_client.post(f"/api/v1/documents/{doc_id}/index")
    assert second_resp.status_code == 200
    assert second_resp.json() == first_resp.json()
    assert fake_embedder.embed_call_count == 1

    # Re-running with force_reindex=true replaces chunks cleanly
    reindex_resp = api_client.post(
        f"/api/v1/documents/{doc_id}/index",
        params={"force_reindex": "true"},
    )
    assert reindex_resp.status_code == 200
    assert reindex_resp.json()["reindexed"] is True
    assert fake_embedder.embed_call_count == 2

    with session_factory() as session:
        new_chunk_ids = [
            chunk.id for chunk in session.scalars(select(DocumentChunk)).all()
        ]
        assert len(new_chunk_ids) == len(original_chunk_ids)
        assert set(new_chunk_ids).isdisjoint(set(original_chunk_ids))


def test_index_endpoint_returns_404_for_missing_document(
    api_client: TestClient,
) -> None:
    missing_id = uuid.uuid4()
    resp = api_client.post(f"/api/v1/documents/{missing_id}/index")

    assert resp.status_code == 404
    body = resp.json()
    assert body["error_code"] == "document_not_found"
    assert body["document_id"] == str(missing_id)


def test_index_endpoint_returns_409_when_document_is_not_completed(
    api_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    token = uuid.uuid4().hex
    with session_factory() as session:
        pending_doc = Document(
            original_filename="pending.pdf",
            stored_filename=f"{token}.pdf",
            storage_path=f"data/uploads/{token}.pdf",
            file_size_bytes=2048,
            sha256_hash="d" * 64,
            status=DocumentStatus.PENDING,
        )
        session.add(pending_doc)
        session.commit()
        doc_id = pending_doc.id

    resp = api_client.post(f"/api/v1/documents/{doc_id}/index")

    assert resp.status_code == 409
    assert resp.json()["error_code"] == "document_not_ready"


def test_embedding_failure_during_force_reindex_preserves_existing_chunks(
    api_client: TestClient,
    session_factory: sessionmaker[Session],
    fake_embedder: FakeEmbeddingProvider,
) -> None:
    pdf_bytes = _build_pdf_bytes(["Important baseline results that must not be lost."])
    doc_id = api_client.post(
        "/api/v1/documents/upload",
        files={"file": ("safe_reindex.pdf", pdf_bytes, "application/pdf")},
    ).json()["id"]

    assert api_client.post(f"/api/v1/documents/{doc_id}/index").status_code == 200
    with session_factory() as session:
        before_ids = [c.id for c in session.scalars(select(DocumentChunk)).all()]

    # Simulate inference failure on force_reindex
    fake_embedder.should_fail = True
    failed_resp = api_client.post(
        f"/api/v1/documents/{doc_id}/index",
        params={"force_reindex": "true"},
    )
    assert failed_resp.status_code == 500
    assert failed_resp.json()["error_code"] == "indexing_failed"

    # Existing chunks and provenance must still be intact
    with session_factory() as session:
        after_ids = [c.id for c in session.scalars(select(DocumentChunk)).all()]
        assert after_ids == before_ids
        assert len(session.scalars(select(DocumentChunkPage)).all()) >= 1


def test_db_commit_failure_rolls_back_chunks_cleanly(
    api_client: TestClient,
    session_factory: sessionmaker[Session],
) -> None:
    pdf_bytes = _build_pdf_bytes(["Rollback test content across a page."])
    doc_id = uuid.UUID(
        api_client.post(
            "/api/v1/documents/upload",
            files={"file": ("rollback.pdf", pdf_bytes, "application/pdf")},
        ).json()["id"]
    )

    chunker = TokenAwareChunker(
        MockTokenizer(),
        target_tokens=16,
        max_tokens=24,
        overlap_tokens=4,
    )
    service = DocumentIndexingService(
        chunker=chunker,
        embedding_provider=FakeEmbeddingProvider(),
    )

    with session_factory() as session:
        session.commit = MagicMock(  # type: ignore[method-assign]
            side_effect=OperationalError("INSERT document_chunks", {}, Exception("db error"))
        )
        with pytest.raises(DocumentIndexingError):
            service.index_document(session, doc_id)

    with session_factory() as session:
        assert session.scalars(select(DocumentChunk)).all() == []
        assert session.scalars(select(DocumentChunkPage)).all() == []
