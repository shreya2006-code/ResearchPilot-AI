"""Unit and API tests for DocumentManagementService and document management endpoints."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.documents import get_document_management_service
from app.core.database import get_db, get_metadata
from app.main import create_app
from app.models import (
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.bm25_retriever import BM25Retriever
from app.services.document_management import DocumentManagementService
from app.services.exceptions import DocumentNotFoundError, DocumentPersistenceError
from app.services.storage import PDFStorageService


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


def _create_document_record(
    session: Session,
    upload_dir: Path,
    *,
    doc_id: uuid.UUID | None = None,
    original_filename: str = "paper.pdf",
    status: DocumentStatus = DocumentStatus.COMPLETED,
    page_count: int | None = 2,
    error_message: str | None = None,
    created_at: datetime | None = None,
    create_physical_file: bool = True,
    with_pages: bool = True,
    with_chunks: bool = False,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
) -> tuple[Document, Path]:
    resolved_id = doc_id or uuid.uuid4()
    stored_filename = f"{uuid.uuid4().hex}.pdf"
    file_path = upload_dir / stored_filename
    if create_physical_file:
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"%PDF-1.4\n% test document payload\n%%EOF\n")

    digest = hashlib.sha256(f"{resolved_id}-{original_filename}".encode()).hexdigest()
    timestamp = created_at or datetime.now(timezone.utc)
    doc = Document(
        id=resolved_id,
        original_filename=original_filename,
        stored_filename=stored_filename,
        storage_path=f"data/uploads/{stored_filename}",
        content_type="application/pdf",
        file_size_bytes=1024,
        sha256_hash=digest,
        status=status,
        page_count=page_count,
        error_message=error_message,
        created_at=timestamp,
        updated_at=timestamp,
    )
    session.add(doc)
    session.flush()

    pages: list[DocumentPage] = []
    if with_pages and status is DocumentStatus.COMPLETED:
        for page_num in (1, 2):
            page = DocumentPage(
                document_id=doc.id,
                page_number=page_num,
                extracted_text=f"Scientific content on page {page_num} of {original_filename}.",
                char_count=48,
            )
            session.add(page)
            pages.append(page)
        session.flush()

    if with_chunks and pages:
        chunk_1 = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            content=f"Transformer attention finding from {original_filename}.",
            token_count=120,
            char_count=55,
            page_start=1,
            page_end=1,
            embedding=[0.01] * 384,
            embedding_model=embedding_model,
        )
        chunk_1.page_spans = [
            DocumentChunkPage(
                document_page_id=pages[0].id,
                page_number=1,
                char_start=0,
                char_end=40,
            )
        ]
        chunk_2 = DocumentChunk(
            document_id=doc.id,
            chunk_index=1,
            content=f"Cross-page benchmark comparison in {original_filename}.",
            token_count=85,
            char_count=52,
            page_start=1,
            page_end=2,
            embedding=[0.02] * 384,
            embedding_model=embedding_model,
        )
        chunk_2.page_spans = [
            DocumentChunkPage(
                document_page_id=pages[0].id,
                page_number=1,
                char_start=40,
                char_end=48,
            ),
            DocumentChunkPage(
                document_page_id=pages[1].id,
                page_number=2,
                char_start=0,
                char_end=44,
            ),
        ]
        session.add_all([chunk_1, chunk_2])

    session.commit()
    return doc, file_path


def _make_client(
    session_factory: sessionmaker[Session],
    management_service: DocumentManagementService,
) -> TestClient:
    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_management_service] = lambda: management_service
    return TestClient(app)


def test_list_documents_pagination_deterministic_ordering_and_no_n_plus_1(
    isolated_engine: Engine,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    service = DocumentManagementService(storage=storage)

    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=5)
    # Two docs with identical newest timestamp to verify deterministic UUID tie-breaking
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_high = uuid.UUID("00000000-0000-0000-0000-000000000002")

    with session_factory() as session:
        doc_old, _ = _create_document_record(
            session, tmp_path, original_filename="oldest.pdf", created_at=t0, with_chunks=False
        )
        doc_tie_high, _ = _create_document_record(
            session, tmp_path, doc_id=id_high, original_filename="tie_high.pdf", created_at=t1, with_chunks=True
        )
        doc_tie_low, _ = _create_document_record(
            session, tmp_path, doc_id=id_low, original_filename="tie_low.pdf", created_at=t1, with_chunks=True
        )
        doc_failed, _ = _create_document_record(
            session,
            tmp_path,
            original_filename="failed.pdf",
            status=DocumentStatus.FAILED,
            page_count=0,
            error_message="No extractable text was found in this PDF.",
            created_at=t0 + timedelta(minutes=2),
            create_physical_file=False,
            with_pages=False,
            with_chunks=False,
        )

    sql_statements: list[str] = []

    def _count_queries(_conn, _cursor, statement, _params, _ctx, _execmany) -> None:
        sql_statements.append(statement)

    event.listen(isolated_engine, "before_cursor_execute", _count_queries)
    try:
        with _make_client(session_factory, service) as client:
            page_1 = client.get("/api/v1/documents", params={"limit": 2, "offset": 0})
            page_2 = client.get("/api/v1/documents", params={"limit": 2, "offset": 2})
            page_empty = client.get("/api/v1/documents", params={"limit": 2, "offset": 10})
    finally:
        event.remove(isolated_engine, "before_cursor_execute", _count_queries)

    assert page_1.status_code == 200
    assert page_2.status_code == 200
    assert page_empty.status_code == 200

    # Fixed query count: 3 per populated page (COUNT + paginated docs + scoped chunk stats)
    # + 1 for empty offset page = 7 total (no N+1, no full-table chunk aggregation).
    assert len(sql_statements) == 7
    chunk_agg_queries = [
        sql for sql in sql_statements if "GROUP BY document_chunks.document_id" in sql
    ]
    assert len(chunk_agg_queries) == 2
    assert all("WHERE document_chunks.document_id IN" in sql for sql in chunk_agg_queries)

    b1 = page_1.json()
    b2 = page_2.json()
    b3 = page_empty.json()

    assert b1["total"] == 4 and b1["limit"] == 2 and b1["offset"] == 0
    assert b2["total"] == 4 and b2["limit"] == 2 and b2["offset"] == 2
    assert b3 == {"items": [], "total": 4, "limit": 2, "offset": 10}

    # Deterministic order: created_at DESC, then id ASC for equal timestamps
    returned_ids = [item["id"] for item in b1["items"] + b2["items"]]
    assert returned_ids == [
        str(doc_tie_low.id),
        str(doc_tie_high.id),
        str(doc_failed.id),
        str(doc_old.id),
    ]

    # Verify indexing metadata across indexed, failed, and unindexed documents
    indexed_item = b1["items"][0]
    assert indexed_item["is_indexed"] is True
    assert indexed_item["chunk_count"] == 2
    assert indexed_item["total_tokens"] == 205
    assert indexed_item["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert "storage_path" not in indexed_item
    assert "stored_filename" not in indexed_item
    assert str(tmp_path) not in page_1.text

    failed_item = b2["items"][0]
    assert failed_item["status"] == "failed"
    assert failed_item["is_indexed"] is False
    assert failed_item["chunk_count"] == 0
    assert failed_item["total_tokens"] == 0
    assert failed_item["embedding_model"] is None
    assert failed_item["error_message"] == "No extractable text was found in this PDF."

    unindexed_item = b2["items"][1]
    assert unindexed_item["status"] == "completed"
    assert unindexed_item["is_indexed"] is False
    assert unindexed_item["chunk_count"] == 0
    assert unindexed_item["total_tokens"] == 0
    assert unindexed_item["embedding_model"] is None


def test_get_document_returns_indexed_unindexed_failed_and_404_for_missing(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    service = DocumentManagementService(storage=storage)

    with session_factory() as session:
        indexed_doc, _ = _create_document_record(
            session, tmp_path, original_filename="indexed.pdf", with_chunks=True
        )
        unindexed_doc, _ = _create_document_record(
            session, tmp_path, original_filename="unindexed.pdf", with_chunks=False
        )
        failed_doc, _ = _create_document_record(
            session,
            tmp_path,
            original_filename="broken.pdf",
            status=DocumentStatus.FAILED,
            page_count=None,
            error_message="PDF exceeds maximum page limit.",
            create_physical_file=False,
            with_pages=False,
        )

    missing_id = uuid.uuid4()
    with _make_client(session_factory, service) as client:
        r_idx = client.get(f"/api/v1/documents/{indexed_doc.id}")
        r_unidx = client.get(f"/api/v1/documents/{unindexed_doc.id}")
        r_fail = client.get(f"/api/v1/documents/{failed_doc.id}")
        r_404 = client.get(f"/api/v1/documents/{missing_id}")

    assert r_idx.status_code == 200
    body_idx = r_idx.json()
    assert body_idx["id"] == str(indexed_doc.id)
    assert body_idx["original_filename"] == "indexed.pdf"
    assert body_idx["status"] == "completed"
    assert body_idx["is_indexed"] is True
    assert body_idx["chunk_count"] == 2
    assert body_idx["total_tokens"] == 205
    assert body_idx["embedding_model"] == "BAAI/bge-small-en-v1.5"
    assert "storage_path" not in body_idx
    assert "stored_filename" not in body_idx

    assert r_unidx.status_code == 200
    body_unidx = r_unidx.json()
    assert body_unidx["status"] == "completed"
    assert body_unidx["is_indexed"] is False
    assert body_unidx["chunk_count"] == 0
    assert body_unidx["total_tokens"] == 0
    assert body_unidx["embedding_model"] is None

    assert r_fail.status_code == 200
    body_fail = r_fail.json()
    assert body_fail["status"] == "failed"
    assert body_fail["is_indexed"] is False
    assert body_fail["error_message"] == "PDF exceeds maximum page limit."

    assert r_404.status_code == 404
    body_404 = r_404.json()
    assert body_404["error_code"] == "document_not_found"
    assert body_404["document_id"] == str(missing_id)


def test_delete_document_cascades_db_rows_deletes_pdf_and_invalidates_bm25(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    bm25 = BM25Retriever()
    service = DocumentManagementService(storage=storage, bm25_retriever=bm25)

    with session_factory() as session:
        target_doc, target_path = _create_document_record(
            session, tmp_path, original_filename="to_delete.pdf", with_chunks=True
        )
        other_doc, other_path = _create_document_record(
            session, tmp_path, original_filename="keep_me.pdf", with_chunks=True
        )
        # Warm BM25 snapshot so we can confirm explicit invalidation clears it
        warm_hits = bm25.search(session, "Transformer attention", top_k=5)
        assert any(h.chunk.document_id == target_doc.id for h in warm_hits)
        assert bm25.rebuild_count == 1
        assert bm25._snapshot is not None

    assert target_path.exists()
    assert other_path.exists()

    with _make_client(session_factory, service) as client:
        resp = client.delete(f"/api/v1/documents/{target_doc.id}")
        after_get = client.get(f"/api/v1/documents/{target_doc.id}")

    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "document_id": str(target_doc.id),
        "original_filename": "to_delete.pdf",
        "status": "deleted",
    }
    assert str(tmp_path) not in resp.text
    assert after_get.status_code == 404

    # Physical PDF removed for deleted doc, untouched for other doc
    assert not target_path.exists()
    assert other_path.exists()

    # BM25 cache explicitly invalidated
    assert bm25._snapshot is None

    # Verify DB cascade removed pages, chunks, and chunk-page spans for deleted doc only
    with session_factory() as session:
        assert session.get(Document, target_doc.id) is None
        assert (
            session.scalars(
                select(DocumentPage).where(DocumentPage.document_id == target_doc.id)
            ).all()
            == []
        )
        assert (
            session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == target_doc.id)
            ).all()
            == []
        )
        remaining_spans = session.scalars(select(DocumentChunkPage)).all()
        other_chunk_ids = {
            c.id
            for c in session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == other_doc.id)
            ).all()
        }
        assert len(other_chunk_ids) == 2
        assert len(remaining_spans) == 3
        assert all(span.chunk_id in other_chunk_ids for span in remaining_spans)

        # Subsequent BM25 search rebuilds cleanly without deleted document
        post_hits = bm25.search(session, "Transformer attention", top_k=5)
        assert bm25.rebuild_count == 2
        assert all(h.chunk.document_id != target_doc.id for h in post_hits)
        assert any(h.chunk.document_id == other_doc.id for h in post_hits)


def test_delete_document_handles_missing_physical_file_and_404_safely(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    invalidation_count = 0

    class _SpyInvalidator:
        def invalidate(self) -> None:
            nonlocal invalidation_count
            invalidation_count += 1

    service = DocumentManagementService(storage=storage, bm25_retriever=_SpyInvalidator())

    with session_factory() as session:
        doc, missing_path = _create_document_record(
            session,
            tmp_path,
            original_filename="already_gone.pdf",
            create_physical_file=False,
            with_chunks=True,
        )

    assert not missing_path.exists()
    missing_id = uuid.uuid4()

    with _make_client(session_factory, service) as client:
        r_del = client.delete(f"/api/v1/documents/{doc.id}")
        r_404 = client.delete(f"/api/v1/documents/{missing_id}")

    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"
    assert invalidation_count == 1

    assert r_404.status_code == 404
    assert r_404.json()["error_code"] == "document_not_found"
    assert r_404.json()["document_id"] == str(missing_id)
    assert invalidation_count == 1


def test_delete_document_db_commit_failure_preserves_physical_pdf_and_bm25_cache(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    invalidated = False

    class _SpyInvalidator:
        def invalidate(self) -> None:
            nonlocal invalidated
            invalidated = True

    service = DocumentManagementService(storage=storage, bm25_retriever=_SpyInvalidator())

    with session_factory() as session:
        doc, pdf_path = _create_document_record(
            session, tmp_path, original_filename="protected.pdf", with_chunks=True
        )

    assert pdf_path.exists()

    with session_factory() as failing_session:
        def fail_commit() -> None:
            raise OperationalError("DELETE FROM documents", {}, Exception("disk full"))

        monkeypatch.setattr(failing_session, "commit", fail_commit)

        with pytest.raises(DocumentPersistenceError, match="Failed to delete"):
            service.delete_document(failing_session, doc.id)

    # DB failure MUST NOT prematurely delete the physical PDF or invalidate BM25
    assert pdf_path.exists()
    assert invalidated is False

    # Document record remains intact in DB
    with session_factory() as verify_session:
        assert verify_session.get(Document, doc.id) is not None


def test_list_documents_validation_boundaries(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    service = DocumentManagementService(storage=storage)

    with session_factory() as session:
        with pytest.raises(ValueError, match="limit"):
            service.list_documents(session, limit=0)
        with pytest.raises(ValueError, match="limit"):
            service.list_documents(session, limit=101)
        with pytest.raises(ValueError, match="limit"):
            service.list_documents(session, limit=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="offset"):
            service.list_documents(session, offset=-1)
        with pytest.raises(ValueError, match="offset"):
            service.list_documents(session, offset=False)  # type: ignore[arg-type]
        with pytest.raises(DocumentNotFoundError):
            service.get_document(session, uuid.uuid4())

    with _make_client(session_factory, service) as client:
        assert client.get("/api/v1/documents", params={"limit": 0}).status_code == 422
        assert client.get("/api/v1/documents", params={"limit": 101}).status_code == 422
        assert client.get("/api/v1/documents", params={"offset": -1}).status_code == 422


def test_get_document_scopes_chunk_aggregation_to_requested_document(
    isolated_engine: Engine,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    service = DocumentManagementService(storage=storage)

    with session_factory() as session:
        doc, _ = _create_document_record(
            session, tmp_path, original_filename="scoped.pdf", with_chunks=True
        )

    sql_statements: list[str] = []

    def _capture(_conn, _cursor, statement, _params, _ctx, _execmany) -> None:
        sql_statements.append(statement)

    event.listen(isolated_engine, "before_cursor_execute", _capture)
    try:
        with _make_client(session_factory, service) as client:
            resp = client.get(f"/api/v1/documents/{doc.id}")
    finally:
        event.remove(isolated_engine, "before_cursor_execute", _capture)

    assert resp.status_code == 200
    assert len(sql_statements) == 1
    assert "WHERE document_chunks.document_id =" in sql_statements[0]


def test_delete_document_isolates_storage_delete_failure_and_still_invalidates_bm25(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    invalidated = False

    class _SpyInvalidator:
        def invalidate(self) -> None:
            nonlocal invalidated
            invalidated = True

    service = DocumentManagementService(storage=storage, bm25_retriever=_SpyInvalidator())

    with session_factory() as session:
        doc, pdf_path = _create_document_record(
            session, tmp_path, original_filename="locked_file.pdf", with_chunks=True
        )

    secret_marker = "secret-storage-token-777"

    def fail_delete_file(_path: Path) -> None:
        raise PermissionError(f"cannot unlink {pdf_path} ({secret_marker})")

    monkeypatch.setattr(storage, "delete_file", fail_delete_file)

    with caplog.at_level("WARNING", logger="app.services.document_management"):
        with _make_client(session_factory, service) as client:
            resp = client.delete(f"/api/v1/documents/{doc.id}")

    assert resp.status_code == 200
    assert resp.json() == {
        "document_id": str(doc.id),
        "original_filename": "locked_file.pdf",
        "status": "deleted",
    }
    assert invalidated is True
    assert secret_marker not in resp.text
    assert str(tmp_path) not in resp.text
    assert secret_marker not in caplog.text
    assert str(tmp_path) not in caplog.text
    assert "PermissionError" in caplog.text

    with session_factory() as verify_session:
        assert verify_session.get(Document, doc.id) is None


def test_delete_document_isolates_bm25_invalidation_failure(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage = PDFStorageService(upload_dir=tmp_path, max_upload_size_bytes=10 * 1024 * 1024)
    secret_marker = "internal-bm25-secret-888"

    class _FailingInvalidator:
        def invalidate(self) -> None:
            raise RuntimeError(f"cache reset crashed: {secret_marker}")

    service = DocumentManagementService(
        storage=storage,
        bm25_retriever=_FailingInvalidator(),
    )

    with session_factory() as session:
        doc, pdf_path = _create_document_record(
            session, tmp_path, original_filename="cache_err.pdf", with_chunks=True
        )

    assert pdf_path.exists()

    with caplog.at_level("WARNING", logger="app.services.document_management"):
        with _make_client(session_factory, service) as client:
            resp = client.delete(f"/api/v1/documents/{doc.id}")

    assert resp.status_code == 200
    assert resp.json() == {
        "document_id": str(doc.id),
        "original_filename": "cache_err.pdf",
        "status": "deleted",
    }
    assert not pdf_path.exists()
    assert secret_marker not in resp.text
    assert secret_marker not in caplog.text
    assert "RuntimeError" in caplog.text

    with session_factory() as verify_session:
        assert verify_session.get(Document, doc.id) is None
