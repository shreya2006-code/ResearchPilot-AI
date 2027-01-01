"""Concurrency, locking, transaction-ownership, and recovery tests for Day 7 Task 4.

Single-process SQLite concurrency tests use file-backed temporary SQLite databases
with ``PRAGMA foreign_keys=ON`` and independent ``Session`` instances per thread.
These tests validate single-process concurrency and recovery state machines only
and do not claim cross-process/multi-worker SQLite safety. Cross-worker database
locking is verified via PostgreSQL ``FOR UPDATE`` SQL compilation tests here and
via opt-in live PostgreSQL multi-connection integration tests in
``test_pgvector_integration.py``.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
import uuid
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, delete, event, select, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, sessionmaker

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
from app.services.concurrency import DocumentLockManager
from app.services.document_indexing import (
    DocumentIndexingService,
    _build_document_lock_query,
)
from app.services.document_ingestion import DocumentIngestionService
from app.services.document_management import (
    DocumentManagementService,
    _build_document_delete_lock_query,
)
from app.services.exceptions import (
    DocumentIndexingError,
    DocumentNotFoundError,
    DocumentNotReadyError,
)
from app.services.model_registry import (
    clear_model_registry,
    get_shared_document_lock_manager,
)
from app.services.pdf_extractor import PyMuPDFExtractor
from app.services.storage import PDFStorageService

_WORD_RE = re.compile(r"\S+")


class _MockTokenizer:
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
            slices.append(
                (text[window[0].start() : window[-1].end()], window[0].start(), window[-1].end())
            )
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
        return (
            text[window[0].start() : window[-1].end()],
            window[0].start(),
            window[-1].end(),
        )


class _ControllableEmbeddingProvider:
    """Thread-safe fake embedder supporting deterministic Event/Barrier hooks."""

    def __init__(
        self,
        *,
        on_embed: Callable[[Sequence[str]], None] | None = None,
    ) -> None:
        self._model_name = "BAAI/bge-small-en-v1.5"
        self._dimension = EMBEDDING_DIMENSION
        self._on_embed = on_embed
        self._count_lock = threading.Lock()
        self.embed_call_count = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        with self._count_lock:
            self.embed_call_count += 1
        if self._on_embed is not None:
            self._on_embed(texts)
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


def _build_pdf_bytes(pages: list[str]) -> bytes:
    pdf = pymupdf.open()
    try:
        for text in pages:
            page = pdf.new_page()
            page.insert_text((72, 72), text)
        return pdf.tobytes()
    finally:
        pdf.close()


@pytest.fixture
def file_sqlite_engine(tmp_path: Path) -> Generator[Engine, None, None]:
    """File-backed SQLite engine allowing independent per-thread sessions."""
    db_file = tmp_path / "concurrent_test.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

    metadata = get_metadata()
    metadata.create_all(engine)
    try:
        yield engine
    finally:
        metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def session_factory(file_sqlite_engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(
        bind=file_sqlite_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


def _insert_completed_document(
    session: Session,
    upload_dir: Path,
    *,
    filename: str = "paper.pdf",
    page_texts: list[str] | None = None,
) -> tuple[Document, Path]:
    texts = page_texts or [
        "Page one discusses transformer attention scaling.",
        "Page two reports benchmark accuracy across datasets.",
    ]
    stored_filename = f"{uuid.uuid4().hex}.pdf"
    upload_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = upload_dir / stored_filename
    pdf_path.write_bytes(_build_pdf_bytes(texts))

    doc = Document(
        original_filename=filename,
        stored_filename=stored_filename,
        storage_path=f"data/uploads/{stored_filename}",
        content_type="application/pdf",
        file_size_bytes=pdf_path.stat().st_size,
        sha256_hash=hashlib.sha256(f"{uuid.uuid4()}-{filename}".encode()).hexdigest(),
        status=DocumentStatus.COMPLETED,
        page_count=len(texts),
    )
    session.add(doc)
    session.flush()
    for page_num, content in enumerate(texts, start=1):
        session.add(
            DocumentPage(
                document_id=doc.id,
                page_number=page_num,
                extracted_text=content,
                char_count=len(content),
            )
        )
    session.commit()
    return doc, pdf_path


# --- 1. DocumentLockManager unit tests ---


def test_document_lock_manager_serializes_same_doc_allows_parallel_other_docs_and_cleans_up_refcounts() -> None:
    manager = DocumentLockManager()
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()

    # A. Verify same-document mutual exclusion and waiting-caller refcount retention
    in_a = threading.Event()
    release_a = threading.Event()
    active_same = 0
    max_active_same = 0
    probe_lock = threading.Lock()
    observed_wait_count = 0

    def hold_a() -> None:
        nonlocal active_same, max_active_same
        with manager.acquire(doc_a):
            with probe_lock:
                active_same += 1
                max_active_same = max(max_active_same, active_same)
            in_a.set()
            assert release_a.wait(timeout=3.0)
            with probe_lock:
                active_same -= 1

    def wait_a() -> None:
        nonlocal active_same, max_active_same
        assert in_a.wait(timeout=3.0)
        with manager.acquire(doc_a):
            with probe_lock:
                active_same += 1
                max_active_same = max(max_active_same, active_same)
            time.sleep(0.01)
            with probe_lock:
                active_same -= 1

    t1 = threading.Thread(target=hold_a)
    t2 = threading.Thread(target=wait_a)
    t1.start()
    t2.start()
    assert in_a.wait(timeout=3.0)
    # Give t2 a moment to register its refcount and block on doc_a's lock
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        entry = manager._entries.get(doc_a)
        if entry is not None and entry.refcount == 2:
            observed_wait_count = entry.refcount
            break
        time.sleep(0.005)
    assert observed_wait_count == 2

    # Unrelated doc_b must acquire immediately while doc_a is held
    b_acquired = False
    with manager.acquire(doc_b):
        b_acquired = True
        assert manager.active_lock_count == 2
    assert b_acquired is True
    assert manager.active_lock_count == 1  # doc_b cleaned up immediately

    release_a.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert max_active_same == 1
    assert manager.active_lock_count == 0  # doc_a cleaned up once all waiters finished

    # B. Exception inside critical section still releases lock and cleans up entry
    with pytest.raises(RuntimeError, match="boom"):
        with manager.acquire(doc_a):
            raise RuntimeError("boom")
    assert manager.active_lock_count == 0


def test_shared_document_lock_manager_registry_and_reset() -> None:
    clear_model_registry()
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            managers = list(pool.map(lambda _: get_shared_document_lock_manager(), range(12)))
        assert len({id(m) for m in managers}) == 1

        first = managers[0]
        clear_model_registry()
        second = get_shared_document_lock_manager()
        assert second is not first
    finally:
        clear_model_registry()


# --- 2. Same-document concurrent indexing (Scenario A) ---


def test_same_document_concurrent_indexing_is_idempotent_with_single_embedding_call(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    with session_factory() as setup_session:
        doc, _ = _insert_completed_document(setup_session, tmp_path, filename="race_a.pdf")

    lock_manager = DocumentLockManager()
    embedder = _ControllableEmbeddingProvider(on_embed=lambda _texts: time.sleep(0.03))
    service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=embedder,
        lock_manager=lock_manager,
    )

    barrier = threading.Barrier(4)

    def run_index(_idx: int):
        barrier.wait(timeout=3.0)
        with session_factory() as thread_session:
            return service.index_document(thread_session, doc.id, force_reindex=False)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run_index, range(4)))

    # Per-document lock ensures only ONE thread computes embeddings; all 4 succeed idempotently
    assert embedder.embed_call_count == 1
    assert all(r.document_id == doc.id for r in results)
    assert all(r.reindexed is False for r in results)
    assert len({r.chunk_count for r in results}) == 1
    assert lock_manager.active_lock_count == 0

    with session_factory() as verify_session:
        chunks = verify_session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == doc.id)
        ).all()
        assert len(chunks) == results[0].chunk_count


# --- 3. Auto-index racing with manual indexing (Scenario B) ---


def test_auto_index_racing_with_manual_indexing_completes_without_duplicates_or_500(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    lock_manager = DocumentLockManager()
    embed_started = threading.Event()
    release_embed = threading.Event()
    first_embed = True
    flag_lock = threading.Lock()

    def pause_first_embed(_texts: Sequence[str]) -> None:
        nonlocal first_embed
        with flag_lock:
            should_pause = first_embed
            first_embed = False
        if should_pause:
            embed_started.set()
            assert release_embed.wait(timeout=5.0)

    embedder = _ControllableEmbeddingProvider(on_embed=pause_first_embed)
    storage = PDFStorageService(
        upload_dir=tmp_path / "uploads",
        max_upload_size_bytes=25 * 1024 * 1024,
    )
    ingestion_service = DocumentIngestionService(storage=storage, extractor=PyMuPDFExtractor())
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=embedder,
        lock_manager=lock_manager,
    )

    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_ingestion_service] = lambda: ingestion_service
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service

    pdf_bytes = _build_pdf_bytes(["Auto-index and manual index race content."])
    auto_response_holder: list[dict] = []
    manual_response_holder: list[tuple[int, dict]] = []

    with TestClient(app) as client:
        def do_auto_upload() -> None:
            resp = client.post(
                "/api/v1/documents/upload",
                params={"auto_index": "true"},
                files={"file": ("race_auto.pdf", pdf_bytes, "application/pdf")},
            )
            assert resp.status_code == 201
            auto_response_holder.append(resp.json())

        t_auto = threading.Thread(target=do_auto_upload)
        t_auto.start()

        # Wait until ingestion committed and auto-index entered Phase 2 embedding
        assert embed_started.wait(timeout=5.0)

        with session_factory() as lookup_session:
            doc = lookup_session.scalars(select(Document)).one()
            doc_id = doc.id

        def do_manual_index() -> None:
            resp = client.post(f"/api/v1/documents/{doc_id}/index")
            manual_response_holder.append((resp.status_code, resp.json()))

        t_manual = threading.Thread(target=do_manual_index)
        t_manual.start()

        # Let manual thread arrive and queue behind doc_id's per-document lock
        time.sleep(0.05)
        release_embed.set()

        t_auto.join(timeout=5.0)
        t_manual.join(timeout=5.0)

    assert len(auto_response_holder) == 1
    assert auto_response_holder[0]["is_indexed"] is True
    assert auto_response_holder[0]["indexing_status"] == "indexed"
    assert len(manual_response_holder) == 1
    assert manual_response_holder[0][0] == 200
    assert manual_response_holder[0][1]["chunk_count"] == auto_response_holder[0]["chunk_count"]
    assert embedder.embed_call_count == 1
    assert lock_manager.active_lock_count == 0


# --- 4. Concurrent force-reindex (Scenario D) ---


def test_concurrent_force_reindex_replaces_chunks_atomically_without_errors(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    with session_factory() as setup_session:
        doc, _ = _insert_completed_document(setup_session, tmp_path, filename="force_race.pdf")

    lock_manager = DocumentLockManager()
    embedder = _ControllableEmbeddingProvider(on_embed=lambda _texts: time.sleep(0.02))
    service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=embedder,
        lock_manager=lock_manager,
    )

    # Seed initial index
    with session_factory() as init_session:
        initial = service.index_document(init_session, doc.id)

    barrier = threading.Barrier(3)

    def run_force_reindex(_idx: int):
        barrier.wait(timeout=3.0)
        with session_factory() as thread_session:
            return service.index_document(thread_session, doc.id, force_reindex=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run_force_reindex, range(3)))

    assert all(r.reindexed is True for r in results)
    assert all(r.chunk_count == initial.chunk_count for r in results)
    assert lock_manager.active_lock_count == 0

    with session_factory() as verify_session:
        chunks = verify_session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == doc.id)
        ).all()
        spans = verify_session.scalars(select(DocumentChunkPage)).all()
        assert len(chunks) == initial.chunk_count
        assert len(spans) >= len(chunks)


# --- 5. Deletion during embedding (Scenarios C & E) ---


def test_document_deleted_during_embedding_raises_not_found_and_leaves_zero_orphans(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    with session_factory() as setup_session:
        doc, pdf_path = _insert_completed_document(
            setup_session, upload_dir, filename="delete_during_embed.pdf"
        )

    assert pdf_path.exists()
    embed_entered = threading.Event()
    delete_done = threading.Event()

    def pause_until_deleted(_texts: Sequence[str]) -> None:
        embed_entered.set()
        assert delete_done.wait(timeout=5.0)

    lock_manager = DocumentLockManager()
    embedder = _ControllableEmbeddingProvider(on_embed=pause_until_deleted)
    indexing_service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=embedder,
        lock_manager=lock_manager,
    )
    storage = PDFStorageService(
        upload_dir=upload_dir,
        max_upload_size_bytes=25 * 1024 * 1024,
    )
    management_service = DocumentManagementService(storage=storage)

    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        with session_factory() as s:
            yield s

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_document_indexing_service] = lambda: indexing_service
    app.dependency_overrides[get_document_management_service] = lambda: management_service

    index_resp_holder: list[tuple[int, dict]] = []

    with TestClient(app) as client:
        def run_index() -> None:
            resp = client.post(f"/api/v1/documents/{doc.id}/index")
            index_resp_holder.append((resp.status_code, resp.json()))

        t_index = threading.Thread(target=run_index)
        t_index.start()

        # Wait until indexing is inside Phase 2 embedding (holding NO DB row lock)
        assert embed_entered.wait(timeout=5.0)

        # Delete the document while embedding is in flight
        del_resp = client.delete(f"/api/v1/documents/{doc.id}")
        assert del_resp.status_code == 200
        assert not pdf_path.exists()
        delete_done.set()

        t_index.join(timeout=5.0)

    # Phase 3 re-check detects deletion and returns clean 404 (never 500 or orphan rows)
    assert len(index_resp_holder) == 1
    assert index_resp_holder[0][0] == 404
    assert index_resp_holder[0][1]["error_code"] == "document_not_found"
    assert lock_manager.active_lock_count == 0

    with session_factory() as verify_session:
        assert verify_session.get(Document, doc.id) is None
        assert verify_session.scalars(select(DocumentPage)).all() == []
        assert verify_session.scalars(select(DocumentChunk)).all() == []
        assert verify_session.scalars(select(DocumentChunkPage)).all() == []


# --- 6. Unrelated documents index concurrently ---


def test_unrelated_documents_index_concurrently_without_blocking_each_other(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    with session_factory() as setup_session:
        doc_a, _ = _insert_completed_document(setup_session, tmp_path, filename="doc_a.pdf")
        doc_b, _ = _insert_completed_document(setup_session, tmp_path, filename="doc_b.pdf")

    lock_manager = DocumentLockManager()
    # Both doc_a and doc_b MUST arrive at the barrier inside embed_texts simultaneously;
    # if a global lock serialized unrelated documents, barrier.wait() would time out!
    overlap_barrier = threading.Barrier(2)

    embedder = _ControllableEmbeddingProvider(
        on_embed=lambda _texts: overlap_barrier.wait(timeout=3.0)
    )
    service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=embedder,
        lock_manager=lock_manager,
    )

    def index_one(target_id: uuid.UUID):
        with session_factory() as s:
            return service.index_document(s, target_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        res_a, res_b = list(pool.map(index_one, [doc_a.id, doc_b.id]))

    assert res_a.document_id == doc_a.id and res_a.chunk_count >= 1
    assert res_b.document_id == doc_b.id and res_b.chunk_count >= 1
    assert lock_manager.active_lock_count == 0


# --- 7. Narrowly scoped IntegrityError recovery ---


def test_integrity_error_recovery_handles_idempotent_conflict_deleted_doc_and_never_masks_other_errors(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    with session_factory() as setup_session:
        doc, _ = _insert_completed_document(setup_session, tmp_path, filename="recovery.pdf")

    service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=_ControllableEmbeddingProvider(),
    )

    # Seed committed chunks so we can simulate a concurrent worker having just committed them
    with session_factory() as seed_session:
        seeded = service.index_document(seed_session, doc.id)

    # Case A: Simulated chunk unique-constraint IntegrityError on force_reindex=False
    #         -> rolls back cleanly and returns existing idempotent summary
    class _FakePGUniqueOrig(Exception):
        sqlstate = "23505"
        diag = type("Diag", (), {"constraint_name": "uq_document_chunks_document_id_chunk_index"})()

    unique_err = IntegrityError("INSERT INTO document_chunks", {}, _FakePGUniqueOrig("duplicate key"))
    with session_factory() as session_a:
        # Force Phase 1 & Phase 3 summary checks to miss once, then fail commit with IntegrityError
        real_summary = service._get_existing_index_summary
        calls = 0

        def fake_summary(s: Session, did: uuid.UUID):
            nonlocal calls
            calls += 1
            if calls <= 2:
                return None
            return real_summary(s, did)

        service._get_existing_index_summary = fake_summary  # type: ignore[method-assign]
        try:
            session_a.commit = MagicMock(side_effect=unique_err)  # type: ignore[method-assign]
            recovered = service.index_document(session_a, doc.id, force_reindex=False)
        finally:
            service._get_existing_index_summary = real_summary  # type: ignore[method-assign]

    assert recovered.document_id == doc.id
    assert recovered.chunk_count == seeded.chunk_count
    assert recovered.reindexed is False

    # Case B: Non-unique IntegrityError (e.g., CheckConstraint) MUST NOT be masked as success
    class _FakePGCheckOrig(Exception):
        sqlstate = "23514"
        diag = type("Diag", (), {"constraint_name": "ck_document_chunks_token_count_positive"})()

    check_err = IntegrityError("INSERT INTO document_chunks", {}, _FakePGCheckOrig("check violation"))
    with session_factory() as session_b:
        calls = 0
        service._get_existing_index_summary = fake_summary  # type: ignore[method-assign]
        try:
            session_b.commit = MagicMock(side_effect=check_err)  # type: ignore[method-assign]
            with pytest.raises(DocumentIndexingError):
                service.index_document(session_b, doc.id, force_reindex=False)
        finally:
            service._get_existing_index_summary = real_summary  # type: ignore[method-assign]

    # Case C: Unique IntegrityError on force_reindex=True MUST NOT be masked as success
    with session_factory() as session_c:
        session_c.commit = MagicMock(side_effect=unique_err)  # type: ignore[method-assign]
        with pytest.raises(DocumentIndexingError):
            service.index_document(session_c, doc.id, force_reindex=True)

    # Case D: IntegrityError when document was deleted concurrently -> DocumentNotFoundError
    with session_factory() as del_session:
        d = del_session.get(Document, doc.id)
        assert d is not None
        del_session.delete(d)
        del_session.commit()

    class _FakeFKOrig(Exception):
        sqlstate = "23503"

    fk_err = IntegrityError("INSERT INTO document_chunks", {}, _FakeFKOrig("fk violation"))
    with session_factory() as session_d:
        with pytest.raises(DocumentNotFoundError):
            service._recover_from_integrity_error(
                session_d,
                doc.id,
                exc=fk_err,
                force_reindex=False,
                owns_transaction=True,
            )


# --- 8. Preservation of externally managed transactions & savepoints ---


def test_externally_managed_transactions_and_savepoints_preserved_on_success_and_failure(
    file_sqlite_engine: Engine,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=_ControllableEmbeddingProvider(),
    )

    # Pattern A: Connection-bound outer transaction (matching test_pgvector_integration.py)
    #            Must NOT be rolled back or prematurely committed on success OR failure.
    with file_sqlite_engine.connect() as connection:
        outer_tx = connection.begin()
        try:
            with Session(bind=connection, autoflush=False, expire_on_commit=False) as session:
                doc = Document(
                    original_filename="outer_tx.pdf",
                    stored_filename=f"{uuid.uuid4().hex}.pdf",
                    storage_path=f"data/uploads/{uuid.uuid4().hex}.pdf",
                    content_type="application/pdf",
                    file_size_bytes=512,
                    sha256_hash="a" * 64,
                    status=DocumentStatus.COMPLETED,
                    page_count=1,
                )
                doc.pages.append(
                    DocumentPage(
                        page_number=1,
                        extracted_text="Uncommitted outer transaction page content.",
                        char_count=43,
                    )
                )
                sibling = Document(
                    original_filename="uncommitted_sibling.pdf",
                    stored_filename=f"{uuid.uuid4().hex}.pdf",
                    storage_path=f"data/uploads/{uuid.uuid4().hex}.pdf",
                    content_type="application/pdf",
                    file_size_bytes=512,
                    sha256_hash="b" * 64,
                    status=DocumentStatus.PENDING,
                    page_count=None,
                )
                session.add_all([doc, sibling])
                session.flush()

                # 1. Successful indexing inside outer transaction
                result = service.index_document(session, doc.id)
                assert result.chunk_count >= 1
                assert outer_tx.is_active is True
                assert session.get(Document, sibling.id) is not None

                # 2. Failed indexing (IntegrityError inside savepoint) must ONLY roll back
                #    the savepoint, keeping outer_tx and sibling document completely intact!
                real_flush = session.flush

                def fail_next_flush(*args, **kwargs):
                    session.flush = real_flush  # type: ignore[method-assign]
                    raise IntegrityError(
                        "INSERT", {}, Exception("CHECK constraint failed: ck_test")
                    )

                session.flush = fail_next_flush  # type: ignore[method-assign]
                with pytest.raises(DocumentIndexingError):
                    service.index_document(session, doc.id, force_reindex=True)

                # Outer transaction & uncommitted sibling row are STILL alive and queryable
                assert outer_tx.is_active is True
                assert session.get(Document, sibling.id) is not None
                assert len(
                    session.scalars(
                        select(DocumentChunk).where(DocumentChunk.document_id == doc.id)
                    ).all()
                ) == result.chunk_count
        finally:
            outer_tx.rollback()

    # After outer_tx.rollback(), NOTHING leaked into the committed database
    with session_factory() as verify_session:
        assert verify_session.scalars(select(Document)).all() == []
        assert verify_session.scalars(select(DocumentChunk)).all() == []

    # Pattern B: Explicit `with session.begin():` caller transaction
    with session_factory() as session:
        with session.begin():
            doc2 = Document(
                original_filename="session_begin.pdf",
                stored_filename=f"{uuid.uuid4().hex}.pdf",
                storage_path=f"data/uploads/{uuid.uuid4().hex}.pdf",
                content_type="application/pdf",
                file_size_bytes=512,
                sha256_hash="c" * 64,
                status=DocumentStatus.COMPLETED,
                page_count=1,
            )
            doc2.pages.append(
                DocumentPage(
                    page_number=1,
                    extracted_text="Session begin outer transaction content.",
                    char_count=40,
                )
            )
            session.add(doc2)
            session.flush()
            res2 = service.index_document(session, doc2.id)
            assert res2.chunk_count >= 1
            assert session.in_transaction() is True

    with session_factory() as verify_session:
        assert len(verify_session.scalars(select(DocumentChunk)).all()) == res2.chunk_count


# --- 9. PostgreSQL FOR UPDATE SQL compilation ---


def test_postgresql_for_update_sql_compilation_on_indexing_and_deletion() -> None:
    doc_id = uuid.uuid4()

    pg_index_sql = str(
        _build_document_lock_query(doc_id, for_update=True).compile(
            dialect=postgresql.dialect()
        )
    )
    sqlite_index_sql = str(
        _build_document_lock_query(doc_id, for_update=False).compile(
            dialect=sqlite.dialect()
        )
    )
    pg_delete_sql = str(
        _build_document_delete_lock_query(doc_id, for_update=True).compile(
            dialect=postgresql.dialect()
        )
    )
    sqlite_delete_sql = str(
        _build_document_delete_lock_query(doc_id, for_update=False).compile(
            dialect=sqlite.dialect()
        )
    )

    assert "FOR UPDATE" in pg_index_sql
    assert "FROM documents" in pg_index_sql
    assert "FOR UPDATE" not in sqlite_index_sql

    assert "FOR UPDATE" in pg_delete_sql
    assert "FROM documents" in pg_delete_sql
    assert "FOR UPDATE" not in sqlite_delete_sql


# --- 10. Safe SQLITE_BUSY handling ---


def test_sqlite_busy_operational_error_rolls_back_safely_without_corruption(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    with session_factory() as setup_session:
        doc, _ = _insert_completed_document(setup_session, tmp_path, filename="busy.pdf")

    service = DocumentIndexingService(
        chunker=TokenAwareChunker(_MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4),
        embedding_provider=_ControllableEmbeddingProvider(),
    )

    with session_factory() as busy_session:
        busy_session.commit = MagicMock(  # type: ignore[method-assign]
            side_effect=OperationalError("INSERT", {}, Exception("database is locked"))
        )
        with pytest.raises(DocumentIndexingError):
            service.index_document(busy_session, doc.id)

    with session_factory() as verify_session:
        assert verify_session.get(Document, doc.id) is not None
        assert verify_session.scalars(select(DocumentChunk)).all() == []
        assert verify_session.scalars(select(DocumentChunkPage)).all() == []


# --- 11. External-transaction identity-map freshness (L1 regression) ---


def test_external_transaction_refreshes_stale_identity_map_during_lock_and_recovery(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    with session_factory() as setup_session:
        doc_status_change, _ = _insert_completed_document(
            setup_session, tmp_path, filename="stale_status.pdf"
        )
        doc_deleted, _ = _insert_completed_document(
            setup_session, tmp_path, filename="stale_deleted.pdf"
        )

    # Case 1: Phase 3 lock query refreshes stale identity-map status -> DocumentNotReadyError
    with session_factory() as session:
        with session.begin():
            # Pre-load COMPLETED document into session identity map
            cached_doc = session.get(Document, doc_status_change.id)
            assert cached_doc is not None and cached_doc.status is DocumentStatus.COMPLETED

            def mutate_status_without_sync(_texts: Sequence[str]) -> None:
                # Update DB row directly without updating identity map, simulating a
                # concurrent status transition visible inside an external transaction.
                session.execute(
                    update(Document)
                    .where(Document.id == doc_status_change.id)
                    .values(status=DocumentStatus.FAILED)
                    .execution_options(synchronize_session=False)
                )

            service = DocumentIndexingService(
                chunker=TokenAwareChunker(
                    _MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4
                ),
                embedding_provider=_ControllableEmbeddingProvider(
                    on_embed=mutate_status_without_sync
                ),
            )

            with pytest.raises(DocumentNotReadyError, match="failed"):
                service.index_document(session, doc_status_change.id)

            # Outer transaction remains active and usable; zero chunks written
            assert session.in_transaction() is True
            assert (
                session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == doc_status_change.id
                    )
                ).all()
                == []
            )

    # Case 2: _recover_from_integrity_error bypasses stale identity map and sees DB deletion
    recovery_service = DocumentIndexingService(
        chunker=TokenAwareChunker(
            _MockTokenizer(), target_tokens=16, max_tokens=24, overlap_tokens=4
        ),
        embedding_provider=_ControllableEmbeddingProvider(),
    )
    fk_err = IntegrityError("INSERT", {}, Exception("FOREIGN KEY constraint failed"))

    with session_factory() as session:
        with session.begin():
            # Pre-load document into identity map, then delete row in DB without sync
            cached_deleted = session.get(Document, doc_deleted.id)
            assert cached_deleted is not None
            session.execute(
                delete(Document)
                .where(Document.id == doc_deleted.id)
                .execution_options(synchronize_session=False)
            )

            with pytest.raises(DocumentNotFoundError):
                recovery_service._recover_from_integrity_error(
                    session,
                    doc_deleted.id,
                    exc=fk_err,
                    force_reindex=False,
                    owns_transaction=False,
                )

            # Caller's outer transaction remains intact
            assert session.in_transaction() is True
