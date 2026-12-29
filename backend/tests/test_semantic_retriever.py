"""Comprehensive offline unit tests for SemanticRetriever (no live DB or model download)."""

from __future__ import annotations

import contextlib
import math
import uuid
from collections.abc import Generator, Sequence
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import Session, selectinload, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import get_metadata
from app.models import (
    EMBEDDING_DIMENSION,
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag import (
    MAX_HNSW_EF_SEARCH,
    EmbeddingGenerationError,
    SemanticRetriever,
)
from app.services.exceptions import InvalidQueryError, RetrievalError


class FakeEmbeddingProvider:
    """Deterministic test double for EmbeddingProvider (no model weights loaded)."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = EMBEDDING_DIMENSION,
        query_vector: list[float] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self._query_vector = (
            query_vector if query_vector is not None else self._unit_basis(0, dimension)
        )
        self._error = error
        self.recorded_queries: list[str] = []

    @staticmethod
    def _unit_basis(index: int, dimension: int = EMBEDDING_DIMENSION) -> list[float]:
        vec = [0.0] * dimension
        vec[index % dimension] = 1.0
        return vec

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._query_vector) for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.recorded_queries.append(query)
        if self._error is not None:
            raise self._error
        return list(self._query_vector)


def _cosine_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return float("nan")
    return 1.0 - (dot / (norm_a * norm_b))


def _sqlite_semantic_executor(
    retriever: SemanticRetriever,
    session: Session,
    query_vector: list[float],
    *,
    top_k: int,
    allowed_doc_ids: frozenset[uuid.UUID] | None,
) -> list[tuple[DocumentChunk, str, float]]:
    """Test-only helper simulating PostgreSQL `<=>` semantics on in-memory SQLite."""
    stmt = (
        select(DocumentChunk, Document.original_filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .options(selectinload(DocumentChunk.page_spans))
        .where(
            Document.status == DocumentStatus.COMPLETED,
            DocumentChunk.embedding.is_not(None),
            DocumentChunk.embedding_model == retriever.embedding_provider.model_name,
        )
    )
    if allowed_doc_ids is not None:
        stmt = stmt.where(DocumentChunk.document_id.in_(sorted(allowed_doc_ids)))

    rows = session.execute(stmt).all()
    scored = [
        (chunk, filename, _cosine_distance(chunk.embedding, query_vector))
        for chunk, filename in rows
    ]
    scored.sort(key=lambda item: item[2])
    return scored[:top_k]


@pytest.fixture
def db_engine() -> Generator[Engine, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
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
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    factory = sessionmaker(
        bind=db_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )
    session = factory()
    try:
        yield session
    finally:
        session.close()


def _seed_chunk(
    session: Session,
    *,
    filename: str,
    content: str,
    embedding: list[float] | None,
    embedding_model: str | None = "BAAI/bge-small-en-v1.5",
    status: DocumentStatus = DocumentStatus.COMPLETED,
    spans: list[tuple[int, int, int]] | None = None,
    chunk_id: uuid.UUID | None = None,
) -> tuple[Document, DocumentChunk]:
    token = uuid.uuid4().hex
    page_specs = spans if spans is not None else [(1, 0, len(content))]
    page_numbers = sorted({p for p, _, _ in page_specs})

    doc = Document(
        original_filename=filename,
        stored_filename=f"{token}.pdf",
        storage_path=f"data/uploads/{token}.pdf",
        file_size_bytes=2048,
        sha256_hash=token.ljust(64, "b")[:64],
        status=status,
        page_count=max(page_numbers),
    )
    pages_by_num: dict[int, DocumentPage] = {}
    for pnum in page_numbers:
        page = DocumentPage(
            page_number=pnum,
            extracted_text=content,
            char_count=len(content),
        )
        doc.pages.append(page)
        pages_by_num[pnum] = page

    session.add(doc)
    session.flush()

    chunk_kwargs: dict[str, Any] = {
        "document_id": doc.id,
        "chunk_index": 0,
        "content": content,
        "token_count": max(len(content.split()), 1),
        "char_count": len(content),
        "page_start": min(page_numbers),
        "page_end": max(page_numbers),
        "embedding": embedding,
        "embedding_model": embedding_model,
    }
    if chunk_id is not None:
        chunk_kwargs["id"] = chunk_id

    chunk = DocumentChunk(**chunk_kwargs)
    chunk.page_spans = [
        DocumentChunkPage(
            document_page_id=pages_by_num[pnum].id,
            page_number=pnum,
            char_start=start,
            char_end=end,
        )
        for pnum, start, end in page_specs
    ]
    session.add(chunk)
    session.commit()
    return doc, chunk


# --- 1. Constructor & Input Validation ---


@pytest.mark.parametrize(
    "bad_ef_search",
    [0, -10, MAX_HNSW_EF_SEARCH + 1, True, False, 1.5],
)
def test_semantic_retriever_validates_hnsw_ef_search(bad_ef_search: Any) -> None:
    provider = FakeEmbeddingProvider()
    with pytest.raises(ValueError, match="hnsw_ef_search"):
        SemanticRetriever(provider, hnsw_ef_search=bad_ef_search)


def test_semantic_retriever_validates_iterative_scan_flag() -> None:
    provider = FakeEmbeddingProvider()
    with pytest.raises(ValueError, match="use_iterative_scan_for_filters"):
        SemanticRetriever(
            provider,
            use_iterative_scan_for_filters="yes",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "query, top_k, document_ids",
    [
        ("", 5, None),
        ("   \n\t ", 5, None),
        ("transformer", 0, None),
        ("transformer", -2, None),
        ("transformer", True, None),
        ("transformer", 5, []),
        ("transformer", 5, ["not-a-uuid"]),
        ("transformer", 5, "not-a-sequence"),
    ],
)
def test_semantic_retriever_validates_search_inputs(
    db_session: Session,
    query: str,
    top_k: int,
    document_ids: Any,
) -> None:
    retriever = SemanticRetriever(FakeEmbeddingProvider())
    with pytest.raises(InvalidQueryError):
        retriever.search(
            db_session,
            query,
            top_k=top_k,
            document_ids=document_ids,
        )


# --- 2 & 3. PostgreSQL SQL Compilation, HNSW ORDER BY, Deferred Embedding & Filters ---


def test_postgresql_sql_compilation_filters_deferred_embedding_and_hnsw_order() -> None:
    provider = FakeEmbeddingProvider(model_name="BAAI/bge-small-en-v1.5")
    retriever = SemanticRetriever(provider)
    query_vec = [0.0] * EMBEDDING_DIMENSION
    query_vec[0] = 1.0

    stmt_unfiltered = retriever.build_query(query_vec, top_k=10, document_ids=None)
    sql_unfiltered = str(stmt_unfiltered.compile(dialect=postgresql.dialect()))

    select_clause, from_and_rest = sql_unfiltered.split("\nFROM ", 1)
    assert "document_chunks.embedding <=> " in select_clause
    assert "AS cosine_distance" in select_clause
    # Raw embedding column must be deferred from SELECT payload (only used in <=> operator)
    assert "document_chunks.embedding," not in select_clause
    assert "documents.original_filename" in select_clause

    assert "documents.status = " in from_and_rest
    assert "document_chunks.embedding IS NOT NULL" in from_and_rest
    assert "document_chunks.embedding_model = " in from_and_rest
    assert "document_chunks.document_id IN" not in from_and_rest
    assert "ORDER BY cosine_distance ASC" in from_and_rest
    # Single HNSW-compatible ORDER BY expression (no secondary SQL column)
    assert "ORDER BY cosine_distance ASC," not in from_and_rest
    assert "LIMIT" in from_and_rest

    doc_id = uuid.uuid4()
    stmt_filtered = retriever.build_query(
        query_vec,
        top_k=5,
        document_ids=frozenset({doc_id}),
    )
    sql_filtered = str(stmt_filtered.compile(dialect=postgresql.dialect()))
    assert "document_chunks.document_id IN" in sql_filtered


# --- 4. Query Embedding Invocation & Invalid Vector Handling ---


def test_query_embedding_invocation_and_invalid_vector_rejection(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = FakeEmbeddingProvider()
    retriever = SemanticRetriever(provider)
    monkeypatch.setattr(
        retriever,
        "_execute_query",
        lambda session, qv, *, top_k, allowed_doc_ids: [],
    )

    assert retriever.search(db_session, "  attention scaling  ", top_k=5) == []
    assert provider.recorded_queries == ["attention scaling"]

    # Wrong dimension rejected
    bad_dim_retriever = SemanticRetriever(
        FakeEmbeddingProvider(query_vector=[0.1] * 128)
    )
    with pytest.raises(RetrievalError, match="query embedding"):
        bad_dim_retriever.search(db_session, "attention", top_k=5)

    # Non-finite NaN vector rejected
    nan_vec = [0.0] * EMBEDDING_DIMENSION
    nan_vec[5] = float("nan")
    bad_nan_retriever = SemanticRetriever(FakeEmbeddingProvider(query_vector=nan_vec))
    with pytest.raises(RetrievalError, match="query embedding"):
        bad_nan_retriever.search(db_session, "attention", top_k=5)

    # EmbeddingGenerationError wrapped in RetrievalError
    failing_retriever = SemanticRetriever(
        FakeEmbeddingProvider(error=EmbeddingGenerationError("model failed"))
    )
    with pytest.raises(RetrievalError, match="query embedding"):
        failing_retriever.search(db_session, "attention", top_k=5)


# --- 5, 6, 7 & 8. Cosine Similarity, Deterministic Ties, Filtering & Provenance ---


def test_semantic_ranking_filtering_provenance_and_similarity_conversion(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query_vec = FakeEmbeddingProvider._unit_basis(0)
    near_vec = [math.sqrt(0.75), math.sqrt(0.25)] + [0.0] * (EMBEDDING_DIMENSION - 2)
    orthogonal_vec = FakeEmbeddingProvider._unit_basis(1)

    doc_a, chunk_a = _seed_chunk(
        db_session,
        filename="attention_2017.pdf",
        content="Scaled dot-product attention scales quadratically.",
        embedding=near_vec,
        spans=[(2, 5, 25), (3, 0, 20)],
    )
    doc_b, chunk_b = _seed_chunk(
        db_session,
        filename="baseline.pdf",
        content="Orthogonal unrelated baseline text.",
        embedding=orthogonal_vec,
        spans=[(1, 0, 35)],
    )
    # Must be excluded: NULL embedding, wrong model, and FAILED document status
    _seed_chunk(
        db_session,
        filename="unembedded.pdf",
        content="No vector yet.",
        embedding=None,
    )
    _seed_chunk(
        db_session,
        filename="wrong_model.pdf",
        content="Old model vector.",
        embedding=query_vec,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    _seed_chunk(
        db_session,
        filename="failed.pdf",
        content="Failed document vector.",
        embedding=query_vec,
        status=DocumentStatus.FAILED,
    )

    provider = FakeEmbeddingProvider(query_vector=query_vec)
    retriever = SemanticRetriever(provider)
    monkeypatch.setattr(
        retriever,
        "_execute_query",
        lambda session, qv, *, top_k, allowed_doc_ids: _sqlite_semantic_executor(
            retriever,
            session,
            qv,
            top_k=top_k,
            allowed_doc_ids=allowed_doc_ids,
        ),
    )

    hits = retriever.search(db_session, "attention", top_k=5)

    assert len(hits) == 2
    assert [h.rank for h in hits] == [1, 2]
    assert [h.source for h in hits] == ["semantic", "semantic"]
    assert [h.chunk.chunk_id for h in hits] == [chunk_a.id, chunk_b.id]
    assert math.isclose(hits[0].score, math.sqrt(0.75), rel_tol=1e-6)
    assert math.isclose(hits[1].score, 0.0, abs_tol=1e-6)

    # Verify full multi-page provenance preserved
    top_chunk = hits[0].chunk
    assert top_chunk.document_id == doc_a.id
    assert top_chunk.original_filename == "attention_2017.pdf"
    assert top_chunk.page_start == 2
    assert top_chunk.page_end == 3
    assert [span.page_number for span in top_chunk.page_spans] == [2, 3]
    assert top_chunk.page_spans[0].char_start == 5
    assert top_chunk.page_spans[0].char_end == 25

    # Document ID filtering (with duplicate UUIDs deduplicated)
    filtered = retriever.search(
        db_session,
        "attention",
        top_k=5,
        document_ids=[doc_b.id, doc_b.id],
    )
    assert len(filtered) == 1
    assert filtered[0].rank == 1
    assert filtered[0].chunk.document_id == doc_b.id
    assert filtered[0].chunk.original_filename == "baseline.pdf"


def test_deterministic_tie_breaking_top_k_and_non_finite_distance_rejection(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_mid = uuid.UUID("00000000-0000-0000-0000-000000000002")
    id_high = uuid.UUID("00000000-0000-0000-0000-000000000003")

    vec = FakeEmbeddingProvider._unit_basis(0)
    _, chunk_high = _seed_chunk(
        db_session, filename="t3.pdf", content="Tie chunk 3", embedding=vec, chunk_id=id_high
    )
    _, chunk_low = _seed_chunk(
        db_session, filename="t1.pdf", content="Tie chunk 1", embedding=vec, chunk_id=id_low
    )
    _, chunk_mid = _seed_chunk(
        db_session, filename="t2.pdf", content="Tie chunk 2", embedding=vec, chunk_id=id_mid
    )

    retriever = SemanticRetriever(FakeEmbeddingProvider())

    # Return rows in unsorted UUID order with identical distance=0.25 -> similarity=0.75
    monkeypatch.setattr(
        retriever,
        "_execute_query",
        lambda session, qv, *, top_k, allowed_doc_ids: [
            (chunk_high, "t3.pdf", 0.25),
            (chunk_low, "t1.pdf", 0.25),
            (chunk_mid, "t2.pdf", 0.25),
        ],
    )
    hits = retriever.search(db_session, "tie test", top_k=2)

    assert len(hits) == 2
    assert [h.rank for h in hits] == [1, 2]
    assert [h.chunk.chunk_id for h in hits] == [id_low, id_mid]
    assert math.isclose(hits[0].score, 0.75, rel_tol=1e-12)

    # Non-finite distance must raise RetrievalError
    for bad_distance in (float("nan"), float("inf"), float("-inf"), None, True):
        monkeypatch.setattr(
            retriever,
            "_execute_query",
            lambda session, qv, *, top_k, allowed_doc_ids, d=bad_distance: [
                (chunk_low, "t1.pdf", d),
            ],
        )
        with pytest.raises(RetrievalError):
            retriever.search(db_session, "bad distance", top_k=5)


# --- 9 & 10. HNSW Session Configuration, Savepoint Safety & SQLAlchemy Error Wrapping ---


class _FakePGSession:
    """Minimal PostgreSQL-dialect Session stub verifying set_config & savepoint behavior."""

    def __init__(
        self,
        *,
        iterative_scan_error: Exception | None = None,
        ef_search_error: Exception | None = None,
        select_error: Exception | None = None,
    ) -> None:
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.settings: dict[str, str] = {}
        self.nested_count = 0
        self.savepoints_committed = 0
        self.savepoints_rolled_back = 0
        self.outer_tx_aborted = False
        self._in_savepoint = False
        self._iterative_scan_error = iterative_scan_error
        self._ef_search_error = ef_search_error
        self._select_error = select_error
        self._bind = type(
            "Bind",
            (),
            {"dialect": type("Dialect", (), {"name": "postgresql"})()},
        )()

    def get_bind(self) -> Any:
        return self._bind

    @contextlib.contextmanager
    def begin_nested(self) -> Generator[None, None, None]:
        self.nested_count += 1
        previous_settings = dict(self.settings)
        self._in_savepoint = True
        try:
            yield
            self.savepoints_committed += 1
        except Exception:
            # Roll back only the savepoint, leaving the outer transaction intact.
            self.settings = previous_settings
            self.savepoints_rolled_back += 1
            raise
        finally:
            self._in_savepoint = False

    def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        if self.outer_tx_aborted:
            raise OperationalError("SELECT", {}, Exception("InFailedSqlTransaction"))

        sql = str(statement)
        bound = dict(params or {})
        self.executed.append((sql, bound))

        if "hnsw.ef_search" in sql:
            if self._ef_search_error is not None:
                if not self._in_savepoint:
                    self.outer_tx_aborted = True
                raise self._ef_search_error
            self.settings["hnsw.ef_search"] = bound["ef_search"]
            return type("Result", (), {"all": lambda self: []})()

        if "hnsw.iterative_scan" in sql:
            if self._iterative_scan_error is not None:
                if not self._in_savepoint:
                    self.outer_tx_aborted = True
                raise self._iterative_scan_error
            self.settings["hnsw.iterative_scan"] = bound["mode"]
            return type("Result", (), {"all": lambda self: []})()

        if self._select_error is not None:
            if not self._in_savepoint:
                self.outer_tx_aborted = True
            raise self._select_error

        return type("Result", (), {"all": lambda self: []})()


def test_hnsw_ef_search_and_iterative_scan_reset_across_same_transaction() -> None:
    retriever = SemanticRetriever(FakeEmbeddingProvider(), hnsw_ef_search=64)
    pg_session = _FakePGSession()

    # 1. Filtered search enables relaxed_order
    assert (
        retriever.search(
            pg_session,  # type: ignore[arg-type]
            "attention",
            top_k=10,
            document_ids=[uuid.uuid4()],
        )
        == []
    )
    assert pg_session.settings["hnsw.ef_search"] == "64"
    assert pg_session.settings["hnsw.iterative_scan"] == "relaxed_order"
    assert pg_session.nested_count == 1
    assert pg_session.savepoints_committed == 1
    assert pg_session.savepoints_rolled_back == 0

    # 2. Subsequent unfiltered search in the SAME transaction resets iterative_scan to off
    assert retriever.search(pg_session, "attention", top_k=50) == []  # type: ignore[arg-type]
    assert pg_session.settings["hnsw.ef_search"] == "100"
    assert pg_session.settings["hnsw.iterative_scan"] == "off"
    assert pg_session.nested_count == 2
    assert pg_session.savepoints_committed == 2
    assert pg_session.savepoints_rolled_back == 0
    assert pg_session.outer_tx_aborted is False

    # 3. Effective ef_search is clamped to MAX_HNSW_EF_SEARCH (1000)
    retriever.search(pg_session, "attention", top_k=600)  # type: ignore[arg-type]
    assert pg_session.settings["hnsw.ef_search"] == str(MAX_HNSW_EF_SEARCH)


def test_use_iterative_scan_for_filters_false_keeps_iterative_scan_off() -> None:
    retriever = SemanticRetriever(
        FakeEmbeddingProvider(),
        hnsw_ef_search=64,
        use_iterative_scan_for_filters=False,
    )
    pg_session = _FakePGSession()

    assert (
        retriever.search(
            pg_session,  # type: ignore[arg-type]
            "attention",
            top_k=5,
            document_ids=[uuid.uuid4()],
        )
        == []
    )
    assert pg_session.settings["hnsw.ef_search"] == "64"
    assert pg_session.settings["hnsw.iterative_scan"] == "off"
    assert not any(
        bound.get("mode") == "relaxed_order" for _, bound in pg_session.executed
    )


def test_hnsw_iterative_scan_savepoint_rollback_preserves_outer_transaction_and_propagates_real_errors() -> None:
    retriever = SemanticRetriever(FakeEmbeddingProvider(), hnsw_ef_search=64)

    # SQLSTATE 42704 (unrecognized configuration parameter) rolls back ONLY savepoint;
    # outer transaction remains healthy and the main SELECT executes afterwards.
    unrecognized_orig = type(
        "FakePGError",
        (Exception,),
        {"sqlstate": "42704"},
    )('unrecognized configuration parameter "hnsw.iterative_scan"')
    pg_old_pgvector = _FakePGSession(
        iterative_scan_error=ProgrammingError("SELECT set_config", {}, unrecognized_orig)
    )
    assert (
        retriever.search(
            pg_old_pgvector,  # type: ignore[arg-type]
            "attention",
            top_k=5,
            document_ids=[uuid.uuid4()],
        )
        == []
    )
    assert pg_old_pgvector.nested_count == 1
    assert pg_old_pgvector.savepoints_rolled_back == 1
    assert pg_old_pgvector.savepoints_committed == 0
    assert pg_old_pgvector.outer_tx_aborted is False
    # Confirm main SELECT ran after the savepoint rollback (3 calls: ef_search, iterative_scan, SELECT)
    assert len(pg_old_pgvector.executed) == 3

    # Arbitrary DB error inside iterative_scan savepoint must NOT be swallowed
    pg_broken = _FakePGSession(
        iterative_scan_error=OperationalError(
            "SELECT set_config",
            {},
            Exception("connection lost"),
        )
    )
    with pytest.raises(RetrievalError, match="semantic retrieval"):
        retriever.search(
            pg_broken,  # type: ignore[arg-type]
            "attention",
            top_k=5,
            document_ids=[uuid.uuid4()],
        )
    assert pg_broken.savepoints_rolled_back == 1

    # Error during hnsw.ef_search propagates as RetrievalError
    pg_ef_broken = _FakePGSession(
        ef_search_error=OperationalError("SELECT set_config", {}, Exception("db error"))
    )
    with pytest.raises(RetrievalError, match="semantic retrieval"):
        retriever.search(pg_ef_broken, "attention", top_k=5)  # type: ignore[arg-type]

    # Error during main SELECT propagates as RetrievalError without leaking raw SQL/secrets
    pg_select_broken = _FakePGSession(
        select_error=OperationalError(
            "SELECT * FROM secret_table",
            {},
            Exception("password=leaked_secret"),
        )
    )
    with pytest.raises(RetrievalError) as exc_info:
        retriever.search(pg_select_broken, "attention", top_k=5)  # type: ignore[arg-type]
    assert "leaked_secret" not in str(exc_info.value)
