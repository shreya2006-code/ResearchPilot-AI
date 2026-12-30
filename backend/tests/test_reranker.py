"""Offline unit tests for CrossEncoderReranker using a deterministic fake cross-encoder."""

from __future__ import annotations

import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from app.rag.reranker import (
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    RerankingError,
    validate_rerank_scores,
)
from app.rag.retrieval_types import (
    HybridSearchHit,
    PageProvenance,
    RetrievedChunk,
)


def _make_hit(
    *,
    chunk_id: uuid.UUID | None = None,
    filename: str = "paper.pdf",
    chunk_index: int = 0,
    content: str = "Scientific text passage.",
    rank: int = 1,
    rrf_score: float = 0.03,
    semantic_rank: int | None = 1,
    semantic_score: float | None = 0.85,
    bm25_rank: int | None = 2,
    bm25_score: float | None = 10.5,
    page_start: int = 2,
    page_end: int = 3,
) -> HybridSearchHit:
    spans = tuple(
        PageProvenance(
            document_page_id=uuid.uuid4(),
            page_number=p,
            char_start=10,
            char_end=40,
        )
        for p in range(page_start, page_end + 1)
    )
    chunk = RetrievedChunk(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        original_filename=filename,
        chunk_index=chunk_index,
        content=content,
        token_count=12,
        page_start=page_start,
        page_end=page_end,
        page_spans=spans,
    )
    return HybridSearchHit(
        chunk=chunk,
        rank=rank,
        rrf_score=rrf_score,
        semantic_rank=semantic_rank,
        semantic_score=semantic_score,
        bm25_rank=bm25_rank,
        bm25_score=bm25_score,
    )


class FakeCrossEncoderModel:
    """Deterministic stub mimicking sentence_transformers.CrossEncoder.predict()."""

    def __init__(
        self,
        scores_by_content: dict[str, float] | None = None,
        *,
        raw_return: Any = None,
        error: Exception | None = None,
    ) -> None:
        self._scores_by_content = scores_by_content or {}
        self._raw_return = raw_return
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        sentences: list[tuple[str, str]],
        *,
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> Any:
        self.calls.append(
            {
                "sentences": list(sentences),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        if self._error is not None:
            raise self._error
        if self._raw_return is not None:
            return self._raw_return
        values = [self._scores_by_content.get(passage, 0.0) for _, passage in sentences]
        return np.asarray(values, dtype=np.float32) if convert_to_numpy else values


# --- Construction & lazy loading tests ---


def test_reranker_constructor_validation() -> None:
    reranker = CrossEncoderReranker()
    assert reranker.model_name == DEFAULT_RERANKER_MODEL
    assert reranker.batch_size == 16
    assert reranker.max_length == 512
    assert reranker.device is None
    assert reranker.is_loaded is False

    with pytest.raises(ValueError, match="model_name"):
        CrossEncoderReranker(model_name="   ")
    with pytest.raises(ValueError, match="batch_size"):
        CrossEncoderReranker(batch_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        CrossEncoderReranker(batch_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_length"):
        CrossEncoderReranker(max_length=0)
    with pytest.raises(ValueError, match="max_length"):
        CrossEncoderReranker(max_length=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="device"):
        CrossEncoderReranker(device="  ")


def test_empty_candidates_returns_empty_without_loading_model() -> None:
    load_count = 0

    def loader() -> FakeCrossEncoderModel:
        nonlocal load_count
        load_count += 1
        return FakeCrossEncoderModel()

    reranker = CrossEncoderReranker(model_loader=loader)

    results = reranker.rerank("flash attention", [])

    assert results == []
    assert load_count == 0
    assert reranker.is_loaded is False


def test_thread_safe_single_lazy_initialization() -> None:
    load_count = 0
    load_lock = threading.Lock()
    fake_model = FakeCrossEncoderModel({"passage A": 2.5})

    def slow_loader() -> FakeCrossEncoderModel:
        nonlocal load_count
        time.sleep(0.03)
        with load_lock:
            load_count += 1
        return fake_model

    reranker = CrossEncoderReranker(model_loader=slow_loader)
    hit = _make_hit(content="passage A")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: reranker.rerank("query", [hit]), range(16)))

    assert load_count == 1
    assert reranker.is_loaded is True
    assert all(len(r) == 1 and r[0].rerank_rank == 1 for r in results)


# --- Scoring, reordering, metadata preservation & batching ---


def test_rerank_reorders_preserves_metadata_and_supports_negative_logits() -> None:
    hit_1 = _make_hit(
        filename="low_relevance.pdf",
        content="General overview of neural networks.",
        rank=1,
        rrf_score=0.032,
        semantic_rank=1,
        semantic_score=0.91,
        bm25_rank=2,
        bm25_score=9.4,
        page_start=1,
        page_end=2,
    )
    hit_2 = _make_hit(
        filename="exact_answer.pdf",
        content="FlashAttention-2 splits work across thread blocks to reduce HBM traffic.",
        rank=2,
        rrf_score=0.029,
        semantic_rank=3,
        semantic_score=0.84,
        bm25_rank=1,
        bm25_score=14.2,
        page_start=4,
        page_end=5,
    )
    hit_3 = _make_hit(
        filename="off_topic.pdf",
        content="Unrelated appendix table.",
        rank=3,
        rrf_score=0.015,
        semantic_rank=None,
        semantic_score=None,
        bm25_rank=5,
        bm25_score=3.1,
        page_start=9,
        page_end=9,
    )

    fake_model = FakeCrossEncoderModel(
        {
            hit_1.chunk.content: -1.25,
            hit_2.chunk.content: 6.75,
            hit_3.chunk.content: -8.50,
        }
    )
    reranker = CrossEncoderReranker(
        batch_size=8,
        max_length=512,
        model_loader=lambda: fake_model,
    )

    original_candidates = [hit_1, hit_2, hit_3]
    snapshot_before = list(original_candidates)

    reranked = reranker.rerank("  FlashAttention-2 HBM traffic  ", original_candidates)

    # Input list is never mutated
    assert original_candidates == snapshot_before
    assert original_candidates[0].rank == 1
    assert original_candidates[0].rerank_rank is None

    # Batched predict() arguments verified
    assert len(fake_model.calls) == 1
    call = fake_model.calls[0]
    assert call["batch_size"] == 8
    assert call["show_progress_bar"] is False
    assert call["convert_to_numpy"] is True
    assert call["sentences"] == [
        ("FlashAttention-2 HBM traffic", hit_1.chunk.content),
        ("FlashAttention-2 HBM traffic", hit_2.chunk.content),
        ("FlashAttention-2 HBM traffic", hit_3.chunk.content),
    ]

    # Order: hit_2 (6.75) -> hit_1 (-1.25) -> hit_3 (-8.50)
    assert [h.chunk.chunk_id for h in reranked] == [
        hit_2.chunk.chunk_id,
        hit_1.chunk.chunk_id,
        hit_3.chunk.chunk_id,
    ]
    assert [h.rank for h in reranked] == [1, 2, 3]
    assert [h.rerank_rank for h in reranked] == [1, 2, 3]
    assert math.isclose(reranked[0].rerank_score or 0.0, 6.75, abs_tol=1e-5)
    assert math.isclose(reranked[1].rerank_score or 0.0, -1.25, abs_tol=1e-5)
    assert math.isclose(reranked[2].rerank_score or 0.0, -8.50, abs_tol=1e-5)

    # All original metadata and provenance preserved exactly
    top = reranked[0]
    assert top.chunk == hit_2.chunk
    assert top.rrf_score == hit_2.rrf_score
    assert top.semantic_rank == 3
    assert top.semantic_score == 0.84
    assert top.bm25_rank == 1
    assert top.bm25_score == 14.2

    third = reranked[2]
    assert third.semantic_rank is None
    assert third.semantic_score is None
    assert third.bm25_rank == 5
    assert third.bm25_score == 3.1


def test_rerank_respects_top_k_after_scoring_all_candidates() -> None:
    hits = [
        _make_hit(content=f"passage {idx}", rank=idx + 1, rrf_score=0.05 - idx * 0.005)
        for idx in range(5)
    ]
    # Make passage 4 (initially rank 5) the highest-scoring hit
    scores = {
        "passage 0": 0.1,
        "passage 1": 1.0,
        "passage 2": 2.0,
        "passage 3": 3.0,
        "passage 4": 9.5,
    }
    fake_model = FakeCrossEncoderModel(scores)
    reranker = CrossEncoderReranker(model_loader=lambda: fake_model)

    top_2 = reranker.rerank("query", hits, top_k=2)

    # All 5 candidates were scored before truncating to top_k=2
    assert len(fake_model.calls[0]["sentences"]) == 5
    assert len(top_2) == 2
    assert [h.chunk.content for h in top_2] == ["passage 4", "passage 3"]
    assert [h.rank for h in top_2] == [1, 2]
    assert [h.rerank_rank for h in top_2] == [1, 2]


def test_rerank_deterministic_tie_breaking() -> None:
    id_low = uuid.UUID("00000000-0000-0000-0000-000000000001")
    id_mid = uuid.UUID("00000000-0000-0000-0000-000000000002")
    id_high = uuid.UUID("00000000-0000-0000-0000-000000000003")

    # Tie on rerank_score -> broken by higher rrf_score, then lower prior rank, then chunk_id
    hit_higher_rrf = _make_hit(
        chunk_id=id_high,
        content="A",
        rank=2,
        rrf_score=0.030,
    )
    hit_same_rrf_low_id = _make_hit(
        chunk_id=id_low,
        content="B",
        rank=1,
        rrf_score=0.020,
    )
    hit_same_rrf_high_id = _make_hit(
        chunk_id=id_mid,
        content="C",
        rank=1,
        rrf_score=0.020,
    )

    fake_model = FakeCrossEncoderModel({"A": 4.0, "B": 4.0, "C": 4.0})
    reranker = CrossEncoderReranker(model_loader=lambda: fake_model)

    # Reverse input order should produce identical deterministic output
    out_forward = reranker.rerank(
        "query", [hit_same_rrf_high_id, hit_same_rrf_low_id, hit_higher_rrf]
    )
    out_reverse = reranker.rerank(
        "query", [hit_higher_rrf, hit_same_rrf_low_id, hit_same_rrf_high_id]
    )

    expected_contents = ["A", "B", "C"]
    assert [h.chunk.content for h in out_forward] == expected_contents
    assert [h.chunk.content for h in out_reverse] == expected_contents


# --- Input & score validation + error wrapping ---


def test_rerank_validates_query_and_top_k() -> None:
    reranker = CrossEncoderReranker(model_loader=lambda: FakeCrossEncoderModel())
    hit = _make_hit()

    with pytest.raises(ValueError, match="query"):
        reranker.rerank("   ", [hit])
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("query", [hit], top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank("query", [hit], top_k=True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_scores, expected_count",
    [
        ([0.5], 2),
        ([float("nan")], 1),
        ([float("inf")], 1),
        ([float("-inf")], 1),
        ([True], 1),
        (["0.5"], 1),
        ([[0.5]], 1),
        (0.5, 1),
        ("not-scores", 1),
    ],
)
def test_validate_rerank_scores_rejects_invalid_outputs(
    bad_scores: Any,
    expected_count: int,
) -> None:
    with pytest.raises(RerankingError):
        validate_rerank_scores(bad_scores, expected_count=expected_count)


def test_reranker_wraps_model_load_and_predict_failures_without_fallback() -> None:
    hit = _make_hit()

    failing_loader = CrossEncoderReranker(
        model_loader=lambda: (_ for _ in ()).throw(RuntimeError("weights corrupted"))
    )
    with pytest.raises(RerankingError, match="initialize"):
        failing_loader.rerank("query", [hit])
    assert failing_loader.is_loaded is False

    failing_predict = CrossEncoderReranker(
        model_loader=lambda: FakeCrossEncoderModel(error=RuntimeError("OOM"))
    )
    with pytest.raises(RerankingError, match="score"):
        failing_predict.rerank("query", [hit])

    invalid_output = CrossEncoderReranker(
        model_loader=lambda: FakeCrossEncoderModel(raw_return=np.asarray([np.nan]))
    )
    with pytest.raises(RerankingError, match="non-finite"):
        invalid_output.rerank("query", [hit])


# --- Audit hardening tests: concurrency, NumPy scalars, num_labels, duplicates, boundaries ---


def test_concurrent_rerank_serializes_predict_without_overlap() -> None:
    state_lock = threading.Lock()
    active_calls = 0
    max_concurrent_calls = 0
    total_calls = 0

    class OverlapDetectingModel:
        num_labels = 1

        def predict(
            self,
            sentences: list[tuple[str, str]],
            *,
            batch_size: int = 16,
            show_progress_bar: bool = False,
            convert_to_numpy: bool = True,
        ) -> np.ndarray:
            nonlocal active_calls, max_concurrent_calls, total_calls
            with state_lock:
                active_calls += 1
                total_calls += 1
                if active_calls > max_concurrent_calls:
                    max_concurrent_calls = active_calls
            try:
                time.sleep(0.015)
                # Score deterministically from (query, passage) to catch any cross-thread mixup
                scores = [
                    10.0 if query in passage else -1.0 for query, passage in sentences
                ]
                return np.asarray(scores, dtype=np.float32)
            finally:
                with state_lock:
                    active_calls -= 1

    reranker = CrossEncoderReranker(model_loader=lambda: OverlapDetectingModel())

    def worker(worker_idx: int) -> tuple[int, list[HybridSearchHit]]:
        tag = f"topic-{worker_idx}"
        h_miss = _make_hit(content=f"unrelated passage for {worker_idx}", rank=1, rrf_score=0.04)
        h_match = _make_hit(content=f"exact answer about {tag}", rank=2, rrf_score=0.02)
        ranked = reranker.rerank(tag, [h_miss, h_match])
        return worker_idx, ranked

    with ThreadPoolExecutor(max_workers=8) as pool:
        outputs = list(pool.map(worker, range(12)))

    assert total_calls == 12
    assert max_concurrent_calls == 1
    for worker_idx, ranked in outputs:
        assert len(ranked) == 2
        assert f"topic-{worker_idx}" in ranked[0].chunk.content
        assert ranked[0].rerank_rank == 1
        assert math.isclose(ranked[0].rerank_score or 0.0, 10.0, abs_tol=1e-5)
        assert ranked[1].rerank_rank == 2
        assert math.isclose(ranked[1].rerank_score or 0.0, -1.0, abs_tol=1e-5)


def test_validate_rerank_scores_accepts_real_python_and_numpy_scalars_and_rejects_bools() -> None:
    # Plain Python list with mixed Python & NumPy real scalars (not an ndarray)
    mixed_list = [1.5, -2, np.float32(3.25), np.float64(-0.5), np.int64(4)]
    validated = validate_rerank_scores(mixed_list, expected_count=5)
    assert len(validated) == 5
    assert all(type(v) is float for v in validated)
    assert math.isclose(validated[0], 1.5, abs_tol=1e-6)
    assert math.isclose(validated[1], -2.0, abs_tol=1e-6)
    assert math.isclose(validated[2], 3.25, abs_tol=1e-6)
    assert math.isclose(validated[3], -0.5, abs_tol=1e-6)
    assert math.isclose(validated[4], 4.0, abs_tol=1e-6)

    # NumPy bool_ must also be rejected
    with pytest.raises(RerankingError):
        validate_rerank_scores([np.bool_(True)], expected_count=1)
    with pytest.raises(RerankingError):
        validate_rerank_scores(np.asarray([True, False]), expected_count=2)
    with pytest.raises(RerankingError):
        validate_rerank_scores([np.float32("nan")], expected_count=1)
    with pytest.raises(RerankingError):
        validate_rerank_scores([np.float64("inf")], expected_count=1)


def test_reranker_rejects_multilabel_model_and_does_not_cache_it() -> None:
    load_attempts = 0

    class MultiLabelCrossEncoder:
        num_labels = 3

        def predict(self, sentences, **_kwargs):
            return np.zeros((len(sentences), 3), dtype=np.float32)

    def loader() -> MultiLabelCrossEncoder:
        nonlocal load_attempts
        load_attempts += 1
        return MultiLabelCrossEncoder()

    reranker = CrossEncoderReranker(model_loader=loader)
    hit = _make_hit()

    with pytest.raises(RerankingError, match="num_labels=1"):
        reranker.rerank("query", [hit])
    assert reranker.is_loaded is False

    # Because the invalid model was never cached, a retry invokes the loader again
    with pytest.raises(RerankingError, match="num_labels=1"):
        reranker.rerank("query", [hit])
    assert load_attempts == 2
    assert reranker.is_loaded is False

    # Boolean num_labels (True == 1 in Python) must also be rejected
    class BoolLabelsModel:
        num_labels = True

        def predict(self, sentences, **_kwargs):
            return [1.0] * len(sentences)

    bool_reranker = CrossEncoderReranker(model_loader=lambda: BoolLabelsModel())
    with pytest.raises(RerankingError, match="num_labels=1"):
        bool_reranker.rerank("query", [hit])
    assert bool_reranker.is_loaded is False


def test_rerank_rejects_duplicate_chunk_ids_before_loading_model() -> None:
    load_count = 0

    def loader() -> FakeCrossEncoderModel:
        nonlocal load_count
        load_count += 1
        return FakeCrossEncoderModel()

    shared_id = uuid.uuid4()
    hit_1 = _make_hit(chunk_id=shared_id, content="Passage A", rank=1)
    hit_2 = _make_hit(chunk_id=shared_id, content="Passage A", rank=2)

    reranker = CrossEncoderReranker(model_loader=loader)

    with pytest.raises(ValueError, match="Duplicate chunk_id"):
        reranker.rerank("query", [hit_1, hit_2])

    assert load_count == 0
    assert reranker.is_loaded is False


def test_rerank_handles_single_candidate_and_multi_batch_pool() -> None:
    # 1. Single candidate
    single = _make_hit(content="Only match", rank=1, rrf_score=0.016)
    single_model = FakeCrossEncoderModel({"Only match": -0.75})
    reranker = CrossEncoderReranker(batch_size=16, model_loader=lambda: single_model)

    single_out = reranker.rerank("query", [single], top_k=5)
    assert len(single_out) == 1
    assert single_out[0].rank == 1
    assert single_out[0].rerank_rank == 1
    assert math.isclose(single_out[0].rerank_score or 0.0, -0.75, abs_tol=1e-5)
    assert single_out[0].chunk == single.chunk

    # 2. Multi-batch pool (25 candidates > batch_size=16)
    hits = [
        _make_hit(content=f"batch passage {i}", rank=i + 1, rrf_score=0.05 - i * 0.001)
        for i in range(25)
    ]
    scores = {f"batch passage {i}": float(i) - 10.0 for i in range(25)}
    multi_model = FakeCrossEncoderModel(scores)
    multi_reranker = CrossEncoderReranker(batch_size=16, model_loader=lambda: multi_model)

    out = multi_reranker.rerank("query", hits, top_k=3)
    assert len(multi_model.calls[0]["sentences"]) == 25
    assert multi_model.calls[0]["batch_size"] == 16
    assert [h.chunk.content for h in out] == [
        "batch passage 24",
        "batch passage 23",
        "batch passage 22",
    ]
    assert [h.rerank_rank for h in out] == [1, 2, 3]
    assert [h.chunk for h in out] == [hits[24].chunk, hits[23].chunk, hits[22].chunk]
