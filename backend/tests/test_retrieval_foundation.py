"""Unit tests for Day 4 Step 1: retrieval config, shared model registry, DTOs, and exceptions."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from app.api.documents import get_document_indexing_service
from app.core.config import Settings
from app.rag.embeddings import BGE_V15_QUERY_INSTRUCTION
from app.rag.retrieval_types import (
    HybridSearchHit,
    PageProvenance,
    RankedChunk,
    RetrievedChunk,
)
from app.services.exceptions import (
    DocumentIngestionError,
    InvalidQueryError,
    RetrievalError,
)
from app.services.model_registry import (
    clear_model_registry,
    get_shared_embedding_provider,
    get_shared_tokenizer,
)


def _sample_chunk() -> RetrievedChunk:
    page_1_id = uuid.uuid4()
    page_2_id = uuid.uuid4()
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        original_filename="flashattention_v2.pdf",
        chunk_index=3,
        content="FlashAttention reduces HBM reads and writes across attention heads.",
        token_count=12,
        page_start=2,
        page_end=3,
        page_spans=(
            PageProvenance(
                document_page_id=page_1_id,
                page_number=2,
                char_start=400,
                char_end=440,
            ),
            PageProvenance(
                document_page_id=page_2_id,
                page_number=3,
                char_start=0,
                char_end=25,
            ),
        ),
    )


# --- Configuration tests ---


def test_retrieval_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.retrieval_default_top_k == 10
    assert settings.retrieval_max_top_k == 50
    assert settings.retrieval_candidate_multiplier == 3
    assert settings.retrieval_rrf_k == 60
    assert settings.retrieval_hnsw_ef_search == 64


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"retrieval_default_top_k": 0},
        {"retrieval_max_top_k": 0},
        {"retrieval_default_top_k": 51, "retrieval_max_top_k": 50},
        {"retrieval_candidate_multiplier": 0},
        {"retrieval_rrf_k": 0},
        {"retrieval_hnsw_ef_search": 0},
        {"retrieval_hnsw_ef_search": 1001},
    ],
)
def test_retrieval_settings_validation_rejects_invalid_values(
    invalid_kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **invalid_kwargs)


# --- Shared model registry tests ---


def test_shared_model_registry_caches_lazy_instances_and_preserves_bge_behavior() -> None:
    clear_model_registry()
    try:
        settings = Settings(_env_file=None)

        embedder_a = get_shared_embedding_provider(settings)
        embedder_b = get_shared_embedding_provider(settings)
        tokenizer_a = get_shared_tokenizer(settings)
        tokenizer_b = get_shared_tokenizer(settings)

        assert embedder_a is embedder_b
        assert tokenizer_a is tokenizer_b
        assert embedder_a.is_loaded is False
        assert embedder_a.model_name == "BAAI/bge-small-en-v1.5"
        assert embedder_a.dimension == 384
        assert embedder_a._query_instruction == BGE_V15_QUERY_INSTRUCTION

        # Changing settings creates a distinct cached entry without clobbering the default
        alt_settings = Settings(_env_file=None, embedding_batch_size=16)
        embedder_alt = get_shared_embedding_provider(alt_settings)
        assert embedder_alt is not embedder_a
    finally:
        clear_model_registry()


def test_shared_model_registry_is_thread_safe_under_concurrent_access() -> None:
    clear_model_registry()
    try:
        settings = Settings(_env_file=None)

        with ThreadPoolExecutor(max_workers=12) as pool:
            embedder_futures = [
                pool.submit(get_shared_embedding_provider, settings) for _ in range(24)
            ]
            tokenizer_futures = [
                pool.submit(get_shared_tokenizer, settings) for _ in range(24)
            ]
            embedders = [f.result() for f in embedder_futures]
            tokenizers = [f.result() for f in tokenizer_futures]

        assert len({id(e) for e in embedders}) == 1
        assert len({id(t) for t in tokenizers}) == 1
        assert embedders[0].is_loaded is False
    finally:
        clear_model_registry()


def test_documents_indexing_dependency_reuses_shared_registry_instances() -> None:
    clear_model_registry()
    try:
        settings = Settings(_env_file=None)
        shared_embedder = get_shared_embedding_provider(settings)
        shared_tokenizer = get_shared_tokenizer(settings)

        indexing_service = get_document_indexing_service(settings)

        assert indexing_service._embedding_provider is shared_embedder
        assert indexing_service._chunker._tokenizer is shared_tokenizer
    finally:
        clear_model_registry()


# --- Retrieval DTO tests ---


def test_page_provenance_validation() -> None:
    page_id = uuid.uuid4()
    prov = PageProvenance(
        document_page_id=page_id,
        page_number=1,
        char_start=0,
        char_end=15,
    )
    assert prov.document_page_id == page_id

    with pytest.raises(ValueError, match="page_number"):
        PageProvenance(page_id, page_number=0, char_start=0, char_end=5)
    with pytest.raises(ValueError, match="char_start"):
        PageProvenance(page_id, page_number=1, char_start=-1, char_end=5)
    with pytest.raises(ValueError, match="char_end"):
        PageProvenance(page_id, page_number=1, char_start=10, char_end=10)


def test_retrieved_chunk_preserves_provenance_and_validates_bounds() -> None:
    chunk = _sample_chunk()
    assert chunk.page_start == 2
    assert chunk.page_end == 3
    assert [span.page_number for span in chunk.page_spans] == [2, 3]

    base = dict(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        original_filename="paper.pdf",
        chunk_index=0,
        content="Text",
        token_count=1,
        page_start=2,
        page_end=3,
    )

    with pytest.raises(ValueError, match="original_filename"):
        RetrievedChunk(**{**base, "original_filename": "   "})
    with pytest.raises(ValueError, match="chunk_index"):
        RetrievedChunk(**{**base, "chunk_index": -1})
    with pytest.raises(ValueError, match="content"):
        RetrievedChunk(**{**base, "content": ""})
    with pytest.raises(ValueError, match="token_count"):
        RetrievedChunk(**{**base, "token_count": 0})
    with pytest.raises(ValueError, match="page_end"):
        RetrievedChunk(**{**base, "page_start": 3, "page_end": 2})
    with pytest.raises(ValueError, match="page_start, page_end"):
        RetrievedChunk(
            **base,
            page_spans=(
                PageProvenance(uuid.uuid4(), page_number=4, char_start=0, char_end=4),
            ),
        )
    with pytest.raises(ValueError, match="ascending"):
        RetrievedChunk(
            **base,
            page_spans=(
                PageProvenance(uuid.uuid4(), page_number=3, char_start=0, char_end=4),
                PageProvenance(uuid.uuid4(), page_number=2, char_start=0, char_end=4),
            ),
        )


def test_ranked_chunk_construction_and_validation() -> None:
    chunk = _sample_chunk()
    semantic_hit = RankedChunk(chunk=chunk, rank=1, score=0.87, source="semantic")
    bm25_hit = RankedChunk(chunk=chunk, rank=2, score=12.4, source="bm25")

    assert semantic_hit.source == "semantic"
    assert bm25_hit.source == "bm25"

    with pytest.raises(ValueError, match="rank"):
        RankedChunk(chunk=chunk, rank=0, score=0.5, source="semantic")
    with pytest.raises(ValueError, match="finite"):
        RankedChunk(chunk=chunk, rank=1, score=float("nan"), source="semantic")
    with pytest.raises(ValueError, match="source"):
        RankedChunk(chunk=chunk, rank=1, score=0.5, source="unknown")  # type: ignore[arg-type]


def test_hybrid_search_hit_construction_and_validation() -> None:
    chunk = _sample_chunk()

    fused = HybridSearchHit(
        chunk=chunk,
        rank=1,
        rrf_score=0.0325,
        semantic_rank=1,
        semantic_score=0.89,
        bm25_rank=2,
        bm25_score=9.4,
    )
    assert fused.semantic_rank == 1
    assert fused.bm25_rank == 2

    semantic_only = HybridSearchHit(
        chunk=chunk,
        rank=2,
        rrf_score=0.0161,
        semantic_rank=2,
        semantic_score=0.82,
    )
    assert semantic_only.bm25_rank is None
    assert semantic_only.bm25_score is None

    with pytest.raises(ValueError, match="at least one"):
        HybridSearchHit(chunk=chunk, rank=1, rrf_score=0.01)
    with pytest.raises(ValueError, match="semantic_rank and semantic_score"):
        HybridSearchHit(chunk=chunk, rank=1, rrf_score=0.01, semantic_rank=1)
    with pytest.raises(ValueError, match="bm25_rank and bm25_score"):
        HybridSearchHit(chunk=chunk, rank=1, rrf_score=0.01, bm25_score=5.0)
    with pytest.raises(ValueError, match="rrf_score"):
        HybridSearchHit(
            chunk=chunk,
            rank=1,
            rrf_score=-0.1,
            semantic_rank=1,
            semantic_score=0.8,
        )
    with pytest.raises(ValueError, match="semantic_score"):
        HybridSearchHit(
            chunk=chunk,
            rank=1,
            rrf_score=0.01,
            semantic_rank=1,
            semantic_score=float("inf"),
        )


# --- Exception tests ---


def test_retrieval_exceptions_hierarchy_and_messages() -> None:
    err = InvalidQueryError("Search query must not be empty.")

    assert isinstance(err, RetrievalError)
    assert isinstance(err, Exception)
    assert not isinstance(err, DocumentIngestionError)
    assert str(err) == "Search query must not be empty."
