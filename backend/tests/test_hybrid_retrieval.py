"""Comprehensive unit and API tests for HybridRetrievalService and POST /api/v1/retrieval/search."""

from __future__ import annotations

import math
import uuid
from collections.abc import Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.retrieval import get_hybrid_retrieval_service
from app.core.config import Settings, get_settings
from app.core.database import get_db, get_metadata
from app.main import create_app
from app.models import (
    Document,
    DocumentChunk,
    DocumentChunkPage,
    DocumentPage,
    DocumentStatus,
)
from app.rag.retrieval_types import (
    PageProvenance,
    RankedChunk,
    RetrievalSource,
    RetrievedChunk,
)
from app.services.exceptions import InvalidQueryError, RetrievalError
from app.services.hybrid_retrieval import (
    MAX_CANDIDATE_K,
    MAX_QUERY_LENGTH,
    HybridRetrievalService,
)
from app.services.model_registry import (
    clear_model_registry,
    get_shared_bm25_retriever,
    get_shared_embedding_provider,
)


def _make_chunk(
    *,
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    filename: str = "paper.pdf",
    chunk_index: int = 0,
    content: str = "Transformer self-attention mechanism.",
    page_start: int = 2,
    page_end: int = 3,
) -> RetrievedChunk:
    cid = chunk_id or uuid.uuid4()
    did = document_id or uuid.uuid4()
    spans = tuple(
        PageProvenance(
            document_page_id=uuid.uuid4(),
            page_number=page_num,
            char_start=0,
            char_end=20,
        )
        for page_num in range(page_start, page_end + 1)
    )
    return RetrievedChunk(
        chunk_id=cid,
        document_id=did,
        original_filename=filename,
        chunk_index=chunk_index,
        content=content,
        token_count=8,
        page_start=page_start,
        page_end=page_end,
        page_spans=spans,
    )


class FakeRetriever:
    """Deterministic stub retriever recording invocations and returning configured hits."""

    def __init__(
        self,
        source: RetrievalSource,
        hits: list[RankedChunk] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.source = source
        self._hits = hits or []
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        session: Session,
        query: str,
        *,
        top_k: int,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> list[RankedChunk]:
        self.calls.append(
            {
                "session": session,
                "query": query,
                "top_k": top_k,
                "document_ids": tuple(document_ids) if document_ids is not None else None,
            }
        )
        if self._error is not None:
            raise self._error
        return list(self._hits[:top_k])


# --- 1. HybridRetrievalService unit tests ---


def test_hybrid_mode_overfetches_candidates_and_fuses_with_rrf() -> None:
    doc_a = uuid.uuid4()
    doc_b = uuid.uuid4()
    chunk_sem_top = _make_chunk(document_id=doc_a, filename="sem_top.pdf", chunk_index=0)
    chunk_shared = _make_chunk(
        document_id=doc_b,
        filename="shared.pdf",
        chunk_index=1,
        page_start=4,
        page_end=5,
    )
    chunk_bm25_top = _make_chunk(document_id=doc_a, filename="bm25_top.pdf", chunk_index=2)

    semantic = FakeRetriever(
        "semantic",
        hits=[
            RankedChunk(chunk=chunk_sem_top, rank=1, score=0.93, source="semantic"),
            RankedChunk(chunk=chunk_shared, rank=2, score=0.87, source="semantic"),
        ],
    )
    bm25 = FakeRetriever(
        "bm25",
        hits=[
            RankedChunk(chunk=chunk_bm25_top, rank=1, score=14.0, source="bm25"),
            RankedChunk(chunk=chunk_shared, rank=2, score=11.5, source="bm25"),
        ],
    )
    service = HybridRetrievalService(
        semantic_retriever=semantic,
        bm25_retriever=bm25,
        default_top_k=10,
        max_top_k=50,
        candidate_multiplier=3,
        rrf_k=60,
    )
    fake_session = object()

    result = service.search(
        fake_session,  # type: ignore[arg-type]
        "  self-attention scaling  ",
        top_k=2,
        document_ids=[doc_a, doc_b],
        mode="hybrid",
    )

    assert result.query == "self-attention scaling"
    assert result.mode == "hybrid"
    assert result.top_k == 2
    assert result.total_results == 2
    assert len(result.hits) == 2

    # Candidate overfetch: 2 * 3 = 6 for both retrievers, same session & doc filter
    assert len(semantic.calls) == 1
    assert len(bm25.calls) == 1
    assert semantic.calls[0]["top_k"] == 6
    assert bm25.calls[0]["top_k"] == 6
    assert semantic.calls[0]["document_ids"] == (doc_a, doc_b)
    assert bm25.calls[0]["document_ids"] == (doc_a, doc_b)
    assert semantic.calls[0]["session"] is fake_session
    assert bm25.calls[0]["session"] is fake_session

    # Shared chunk boosted to rank #1 via RRF (1/62 + 1/62)
    top_hit = result.hits[0]
    assert top_hit.rank == 1
    assert top_hit.chunk == chunk_shared
    assert top_hit.semantic_rank == 2
    assert top_hit.semantic_score == 0.87
    assert top_hit.bm25_rank == 2
    assert top_hit.bm25_score == 11.5
    assert math.isclose(top_hit.rrf_score, (1.0 / 62) + (1.0 / 62), rel_tol=1e-12)


def test_hybrid_mode_caps_candidate_k_at_max_candidate_k() -> None:
    semantic = FakeRetriever("semantic", hits=[])
    bm25 = FakeRetriever("bm25", hits=[])
    service = HybridRetrievalService(
        semantic_retriever=semantic,
        bm25_retriever=bm25,
        default_top_k=10,
        max_top_k=50,
        candidate_multiplier=5,
        max_candidate_k=MAX_CANDIDATE_K,
    )

    result = service.search(object(), "attention", top_k=50, mode="hybrid")  # type: ignore[arg-type]

    assert result.total_results == 0
    assert result.hits == ()
    # 50 * 5 = 250 -> capped cleanly at MAX_CANDIDATE_K (200)
    assert semantic.calls[0]["top_k"] == MAX_CANDIDATE_K
    assert bm25.calls[0]["top_k"] == MAX_CANDIDATE_K


def test_semantic_only_and_bm25_only_modes_do_not_call_other_retriever_or_overfetch() -> None:
    chunk_s = _make_chunk(filename="sem.pdf")
    chunk_b = _make_chunk(filename="bm25.pdf")

    semantic = FakeRetriever(
        "semantic",
        hits=[RankedChunk(chunk=chunk_s, rank=1, score=0.91, source="semantic")],
    )
    bm25 = FakeRetriever(
        "bm25",
        hits=[RankedChunk(chunk=chunk_b, rank=1, score=12.3, source="bm25")],
    )
    service = HybridRetrievalService(
        semantic_retriever=semantic,
        bm25_retriever=bm25,
        candidate_multiplier=3,
        rrf_k=60,
    )

    sem_result = service.search(object(), "attention", top_k=4, mode="semantic")  # type: ignore[arg-type]
    assert len(semantic.calls) == 1
    assert semantic.calls[0]["top_k"] == 4  # no candidate multiplier in single mode
    assert len(bm25.calls) == 0
    assert sem_result.mode == "semantic"
    assert sem_result.total_results == 1
    assert sem_result.hits[0].semantic_rank == 1
    assert sem_result.hits[0].semantic_score == 0.91
    assert sem_result.hits[0].bm25_rank is None
    assert sem_result.hits[0].bm25_score is None

    bm25_result = service.search(object(), "attention", top_k=7, mode="bm25")  # type: ignore[arg-type]
    assert len(semantic.calls) == 1  # unchanged!
    assert len(bm25.calls) == 1
    assert bm25.calls[0]["top_k"] == 7  # no candidate multiplier in single mode
    assert bm25_result.mode == "bm25"
    assert bm25_result.total_results == 1
    assert bm25_result.hits[0].bm25_rank == 1
    assert bm25_result.hits[0].bm25_score == 12.3
    assert bm25_result.hits[0].semantic_rank is None
    assert bm25_result.hits[0].semantic_score is None


def test_hybrid_service_does_not_silently_fallback_on_retriever_failure() -> None:
    chunk = _make_chunk()
    ok_bm25 = FakeRetriever(
        "bm25",
        hits=[RankedChunk(chunk=chunk, rank=1, score=8.0, source="bm25")],
    )
    failing_sem = FakeRetriever("semantic", error=RetrievalError("pgvector unavailable"))

    service_sem_fail = HybridRetrievalService(
        semantic_retriever=failing_sem,
        bm25_retriever=ok_bm25,
    )
    with pytest.raises(RetrievalError, match="pgvector unavailable"):
        service_sem_fail.search(object(), "attention", mode="hybrid")  # type: ignore[arg-type]
    # Must fail immediately without silently running BM25 fallback
    assert len(ok_bm25.calls) == 0

    ok_sem = FakeRetriever(
        "semantic",
        hits=[RankedChunk(chunk=chunk, rank=1, score=0.88, source="semantic")],
    )
    failing_bm25 = FakeRetriever("bm25", error=RetrievalError("bm25 failed"))
    service_bm25_fail = HybridRetrievalService(
        semantic_retriever=ok_sem,
        bm25_retriever=failing_bm25,
    )
    with pytest.raises(RetrievalError, match="bm25 failed"):
        service_bm25_fail.search(object(), "attention", mode="hybrid")  # type: ignore[arg-type]


def test_hybrid_service_wraps_rrf_metadata_mismatch_into_retrieval_error() -> None:
    shared_id = uuid.uuid4()
    chunk_v1 = _make_chunk(chunk_id=shared_id, content="Version A content")
    chunk_v2 = _make_chunk(chunk_id=shared_id, content="Version B conflicting content")

    service = HybridRetrievalService(
        semantic_retriever=FakeRetriever(
            "semantic",
            hits=[RankedChunk(chunk=chunk_v1, rank=1, score=0.9, source="semantic")],
        ),
        bm25_retriever=FakeRetriever(
            "bm25",
            hits=[RankedChunk(chunk=chunk_v2, rank=1, score=10.0, source="bm25")],
        ),
    )

    with pytest.raises(RetrievalError, match="inconsistent chunk metadata"):
        service.search(object(), "attention", mode="hybrid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "query, top_k, mode, doc_ids",
    [
        ("", 5, "hybrid", None),
        ("   \n\t ", 5, "hybrid", None),
        ("a" * (MAX_QUERY_LENGTH + 1), 5, "hybrid", None),
        ("attention", 0, "hybrid", None),
        ("attention", -1, "hybrid", None),
        ("attention", True, "hybrid", None),
        ("attention", 51, "hybrid", None),
        ("attention", 5, "invalid_mode", None),
        ("attention", 5, "hybrid", []),
        ("attention", 5, "hybrid", ["not-a-uuid"]),
    ],
)
def test_hybrid_service_validates_inputs(
    query: str,
    top_k: Any,
    mode: Any,
    doc_ids: Any,
) -> None:
    service = HybridRetrievalService(
        semantic_retriever=FakeRetriever("semantic"),
        bm25_retriever=FakeRetriever("bm25"),
        max_top_k=50,
    )

    with pytest.raises(InvalidQueryError):
        service.search(
            object(),  # type: ignore[arg-type]
            query,
            top_k=top_k,
            mode=mode,
            document_ids=doc_ids,
        )


def test_hybrid_service_rejects_duplicate_document_ids() -> None:
    dup_id = uuid.uuid4()
    service = HybridRetrievalService(
        semantic_retriever=FakeRetriever("semantic"),
        bm25_retriever=FakeRetriever("bm25"),
    )

    with pytest.raises(InvalidQueryError, match="duplicate"):
        service.search(
            object(),  # type: ignore[arg-type]
            "attention",
            document_ids=[dup_id, dup_id],
        )


# --- 2. Shared BM25 registry & lazy embedding guarantee ---


def test_shared_bm25_retriever_reused_thread_safely_and_cleared_by_registry() -> None:
    clear_model_registry()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            instances = list(pool.map(lambda _: get_shared_bm25_retriever(), range(16)))

        assert len({id(inst) for inst in instances}) == 1
        first = instances[0]

        clear_model_registry()
        after_clear = get_shared_bm25_retriever()
        assert after_clear is not first
    finally:
        clear_model_registry()


def test_shared_bm25_retriever_rejects_boolean_params_even_when_numeric_key_is_cached() -> None:
    clear_model_registry()
    try:
        # Warm cache with numeric (1.0, 0.0) which equals (float(True), float(False))
        cached = get_shared_bm25_retriever(k1=1.0, b=0.0)
        assert cached is not None

        with pytest.raises(ValueError, match="k1"):
            get_shared_bm25_retriever(k1=True, b=0.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="b"):
            get_shared_bm25_retriever(k1=1.0, b=False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="k1"):
            get_shared_bm25_retriever(k1=True, b=False)  # type: ignore[arg-type]
    finally:
        clear_model_registry()


def test_get_hybrid_retrieval_service_supports_max_top_k_above_default_candidate_cap() -> None:
    clear_model_registry()
    try:
        high_top_k_settings = Settings(
            _env_file=None,
            retrieval_default_top_k=10,
            retrieval_max_top_k=250,
            retrieval_candidate_multiplier=3,
        )
        service = get_hybrid_retrieval_service(high_top_k_settings)

        assert service._max_top_k == 250
        assert service._max_candidate_k >= 250
    finally:
        clear_model_registry()


# --- 3. FastAPI POST /api/v1/retrieval/search endpoint tests ---


@pytest.fixture
def isolated_sqlite_engine() -> Generator[Engine, None, None]:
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


def test_bm25_only_api_request_uses_shared_bm25_and_never_loads_embedding_model(
    isolated_sqlite_engine: Engine,
) -> None:
    clear_model_registry()
    factory = sessionmaker(
        bind=isolated_sqlite_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )

    with factory() as seed_session:
        token = uuid.uuid4().hex
        doc = Document(
            original_filename="bge_retrieval.pdf",
            stored_filename=f"{token}.pdf",
            storage_path=f"data/uploads/{token}.pdf",
            file_size_bytes=2048,
            sha256_hash=token.ljust(64, "c")[:64],
            status=DocumentStatus.COMPLETED,
            page_count=2,
        )
        page1 = DocumentPage(
            page_number=1,
            extracted_text="FlashAttention-2 improves HBM throughput.",
            char_count=41,
        )
        doc.pages.append(page1)
        seed_session.add(doc)
        seed_session.flush()

        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            content="FlashAttention-2 improves HBM throughput.",
            token_count=5,
            char_count=41,
            page_start=1,
            page_end=1,
        )
        chunk.page_spans.append(
            DocumentChunkPage(
                document_page_id=page1.id,
                page_number=1,
                char_start=0,
                char_end=41,
            )
        )
        seed_session.add(chunk)
        seed_session.commit()

    app = create_app()
    test_settings = Settings(_env_file=None)

    def override_get_db() -> Generator[Session, None, None]:
        session = factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db] = override_get_db

    try:
        shared_embedder = get_shared_embedding_provider(test_settings)
        shared_bm25 = get_shared_bm25_retriever()
        assert shared_embedder.is_loaded is False

        with TestClient(app) as client:
            resp_1 = client.post(
                "/api/v1/retrieval/search",
                json={"query": "FlashAttention-2", "mode": "bm25", "top_k": 5},
            )
            resp_2 = client.post(
                "/api/v1/retrieval/search",
                json={"query": "HBM throughput", "mode": "bm25"},
            )

        assert resp_1.status_code == 200
        assert resp_2.status_code == 200
        # Embedding model weights must NEVER have been loaded by BM25-only requests
        assert shared_embedder.is_loaded is False
        # Shared BM25 retriever built corpus exactly once across both requests
        assert shared_bm25.rebuild_count == 1

        body = resp_1.json()
        assert body["mode"] == "bm25"
        assert body["top_k"] == 5
        assert body["total_results"] == 1
        hit = body["results"][0]
        assert hit["rank"] == 1
        assert hit["original_filename"] == "bge_retrieval.pdf"
        assert hit["semantic_rank"] is None
        assert hit["semantic_score"] is None
        assert hit["bm25_rank"] == 1
        assert hit["bm25_score"] > 0.0
        assert len(hit["page_spans"]) == 1
        assert hit["page_spans"][0]["page_number"] == 1
    finally:
        app.dependency_overrides.clear()
        clear_model_registry()


def test_api_search_response_serialization_provenance_and_empty_results() -> None:
    app = create_app()
    chunk = _make_chunk(
        filename="attention_is_all_you_need.pdf",
        content="Multi-head attention allows attending to different subspaces.",
        page_start=3,
        page_end=4,
    )

    service = HybridRetrievalService(
        semantic_retriever=FakeRetriever(
            "semantic",
            hits=[RankedChunk(chunk=chunk, rank=1, score=0.92, source="semantic")],
        ),
        bm25_retriever=FakeRetriever(
            "bm25",
            hits=[RankedChunk(chunk=chunk, rank=2, score=10.4, source="bm25")],
        ),
        default_top_k=10,
        max_top_k=25,
    )

    def override_get_db() -> Generator[Any, None, None]:
        yield object()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_hybrid_retrieval_service] = lambda: service

    with TestClient(app) as client:
        # 1. Hybrid hit with full provenance & both scores
        resp = client.post(
            "/api/v1/retrieval/search",
            json={"query": "multi-head attention"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "multi-head attention"
        assert data["mode"] == "hybrid"
        assert data["top_k"] == 10
        assert data["total_results"] == 1
        hit = data["results"][0]
        assert hit["chunk_id"] == str(chunk.chunk_id)
        assert hit["document_id"] == str(chunk.document_id)
        assert hit["original_filename"] == "attention_is_all_you_need.pdf"
        assert hit["page_start"] == 3
        assert hit["page_end"] == 4
        assert [s["page_number"] for s in hit["page_spans"]] == [3, 4]
        assert hit["semantic_rank"] == 1
        assert hit["semantic_score"] == 0.92
        assert hit["bm25_rank"] == 2
        assert hit["bm25_score"] == 10.4
        assert math.isclose(hit["rrf_score"], (1.0 / 61) + (1.0 / 62), rel_tol=1e-12)

        # 2. Exceeding configured max_top_k (25) -> HTTP 400 InvalidQueryError
        too_high = client.post(
            "/api/v1/retrieval/search",
            json={"query": "attention", "top_k": 26},
        )
        assert too_high.status_code == 400
        assert too_high.json()["error_code"] == "invalid_query"

        # 3. Empty results returns 200 with empty list
        app.dependency_overrides[get_hybrid_retrieval_service] = lambda: (
            HybridRetrievalService(
                semantic_retriever=FakeRetriever("semantic", hits=[]),
                bm25_retriever=FakeRetriever("bm25", hits=[]),
            )
        )
        empty_resp = client.post(
            "/api/v1/retrieval/search",
            json={"query": "no matches"},
        )
        assert empty_resp.status_code == 200
        assert empty_resp.json()["total_results"] == 0
        assert empty_resp.json()["results"] == []

    app.dependency_overrides.clear()


def test_api_schema_validation_and_sanitized_500_error_mapping() -> None:
    app = create_app()
    dup_id = str(uuid.uuid4())

    def override_get_db() -> Generator[Any, None, None]:
        yield object()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_hybrid_retrieval_service] = lambda: (
        HybridRetrievalService(
            semantic_retriever=FakeRetriever(
                "semantic",
                error=RetrievalError("postgresql://secret_user:secret_pass@host/db failed"),
            ),
            bm25_retriever=FakeRetriever("bm25"),
        )
    )

    with TestClient(app) as client:
        # Schema-level validation rejections (422)
        for bad_payload in (
            {"query": "   "},
            {"query": "x" * 2001},
            {"query": "attention", "top_k": 0},
            {"query": "attention", "top_k": True},
            {"query": "attention", "mode": "vector"},
            {"query": "attention", "document_ids": []},
            {"query": "attention", "document_ids": [dup_id, dup_id]},
            {"query": "attention", "limit": 5},
            {"query": "attention", "document_id": dup_id},
        ):
            resp = client.post("/api/v1/retrieval/search", json=bad_payload)
            assert resp.status_code == 422

        # RetrievalError -> sanitized HTTP 500 (never leaks internal details/secrets)
        err_resp = client.post(
            "/api/v1/retrieval/search",
            json={"query": "attention", "mode": "hybrid"},
        )
        assert err_resp.status_code == 500
        assert err_resp.json() == {
            "detail": "Failed to execute document retrieval.",
            "error_code": "retrieval_failed",
        }
        assert "secret_pass" not in err_resp.text
        assert "postgresql://" not in err_resp.text

    app.dependency_overrides.clear()
