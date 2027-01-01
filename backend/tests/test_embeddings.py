"""Unit tests for lazy SentenceTransformer embedding generation and validation."""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from app.rag.embeddings import (
    BGE_V15_QUERY_INSTRUCTION,
    EmbeddingGenerationError,
    SentenceTransformerEmbeddingProvider,
    validate_embedding_vectors,
)


class FakeSentenceTransformer:
    """Fast deterministic stub mimicking SentenceTransformer.encode()."""

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension
        self.calls: list[dict[str, Any]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        self.calls.append(
            {
                "sentences": sentences,
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "show_progress_bar": show_progress_bar,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        rows = []
        for idx, text in enumerate(sentences):
            vec = np.zeros(self._dimension, dtype=np.float32)
            vec[idx % self._dimension] = float(len(text))
            vec[(idx + 1) % self._dimension] = 1.0
            if normalize_embeddings:
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
            rows.append(vec)
        return np.vstack(rows)


def test_embedding_provider_is_lazy_until_first_use() -> None:
    load_count = 0

    def loader() -> FakeSentenceTransformer:
        nonlocal load_count
        load_count += 1
        return FakeSentenceTransformer(384)

    provider = SentenceTransformerEmbeddingProvider(model_loader=loader)
    assert provider.is_loaded is False
    assert load_count == 0

    # Empty input must not even trigger model loading
    assert provider.embed_texts([]) == []
    assert provider.is_loaded is False
    assert load_count == 0

    vectors = provider.embed_texts(["Transformer architecture overview"])
    assert provider.is_loaded is True
    assert load_count == 1
    assert len(vectors) == 1
    assert len(vectors[0]) == 384

    # Subsequent calls reuse the loaded model
    provider.embed_texts(["Second passage"])
    assert load_count == 1


def test_embedding_provider_passes_batch_size_and_normalizes_vectors() -> None:
    fake_model = FakeSentenceTransformer(384)
    provider = SentenceTransformerEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        batch_size=32,
        normalize_embeddings=True,
        model_loader=lambda: fake_model,
    )

    vectors = provider.embed_texts(["Passage one", "Passage two"])

    assert len(vectors) == 2
    assert len(fake_model.calls) == 1
    call = fake_model.calls[0]
    assert call["batch_size"] == 32
    assert call["normalize_embeddings"] is True
    assert call["show_progress_bar"] is False

    for vec in vectors:
        assert len(vec) == 384
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-5)


def test_embed_query_applies_bge_instruction_prefix() -> None:
    fake_model = FakeSentenceTransformer(384)
    provider = SentenceTransformerEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        model_loader=lambda: fake_model,
    )

    vec = provider.embed_query("How does FlashAttention reduce HBM traffic?")

    assert len(vec) == 384
    assert fake_model.calls[0]["sentences"] == [
        f"{BGE_V15_QUERY_INSTRUCTION}How does FlashAttention reduce HBM traffic?"
    ]


def test_embedding_validation_rejects_wrong_dimension_and_non_finite_values() -> None:
    with pytest.raises(EmbeddingGenerationError, match="dimension"):
        validate_embedding_vectors(
            [[0.1] * 128],
            expected_count=1,
            expected_dimension=384,
        )

    bad_nan = [0.0] * 384
    bad_nan[10] = float("nan")
    with pytest.raises(EmbeddingGenerationError, match="non-finite"):
        validate_embedding_vectors(
            [bad_nan],
            expected_count=1,
            expected_dimension=384,
        )

    bad_inf = [0.0] * 384
    bad_inf[0] = float("inf")
    with pytest.raises(EmbeddingGenerationError, match="non-finite"):
        validate_embedding_vectors(
            [bad_inf],
            expected_count=1,
            expected_dimension=384,
        )

    with pytest.raises(EmbeddingGenerationError, match="Expected 2"):
        validate_embedding_vectors(
            [[0.1] * 384],
            expected_count=2,
            expected_dimension=384,
        )


def test_provider_rejects_model_dimension_mismatch_and_blank_inputs() -> None:
    provider = SentenceTransformerEmbeddingProvider(
        dimension=384,
        model_loader=lambda: FakeSentenceTransformer(768),
    )

    with pytest.raises(EmbeddingGenerationError, match="does not match"):
        provider.embed_texts(["Test sentence"])

    valid_provider = SentenceTransformerEmbeddingProvider(
        dimension=384,
        model_loader=lambda: FakeSentenceTransformer(384),
    )
    with pytest.raises(EmbeddingGenerationError, match="empty"):
        valid_provider.embed_texts(["   "])
    with pytest.raises(EmbeddingGenerationError, match="empty"):
        valid_provider.embed_query("   ")


def test_embedding_provider_serializes_concurrent_encode_calls_across_threads() -> None:
    """Concurrent embed_texts() and embed_query() calls must never overlap inside encode()."""

    class OverlapDetectingSentenceTransformer(FakeSentenceTransformer):
        def __init__(self, dimension: int = 384) -> None:
            super().__init__(dimension=dimension)
            self._probe_lock = threading.Lock()
            self._active_calls = 0
            self.max_concurrent_calls = 0
            self.overlap_detected = False

        def encode(
            self,
            sentences: list[str],
            *,
            batch_size: int = 32,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
            convert_to_numpy: bool = True,
        ) -> np.ndarray:
            with self._probe_lock:
                self._active_calls += 1
                if self._active_calls > self.max_concurrent_calls:
                    self.max_concurrent_calls = self._active_calls
                if self._active_calls > 1:
                    self.overlap_detected = True
            try:
                # Hold encode() briefly so unprotected threads would reliably overlap.
                time.sleep(0.015)
                return super().encode(
                    sentences,
                    batch_size=batch_size,
                    normalize_embeddings=normalize_embeddings,
                    show_progress_bar=show_progress_bar,
                    convert_to_numpy=convert_to_numpy,
                )
            finally:
                with self._probe_lock:
                    self._active_calls -= 1

    load_count = 0
    load_lock = threading.Lock()
    fake_model = OverlapDetectingSentenceTransformer(dimension=384)

    def loader() -> OverlapDetectingSentenceTransformer:
        nonlocal load_count
        time.sleep(0.01)
        with load_lock:
            load_count += 1
        return fake_model

    provider = SentenceTransformerEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        batch_size=32,
        normalize_embeddings=True,
        model_loader=loader,
    )

    worker_count = 8
    barrier = threading.Barrier(worker_count)

    def worker(idx: int) -> tuple[str, list[float]]:
        barrier.wait()
        if idx % 2 == 0:
            text = f"Passage content number {idx}"
            vectors = provider.embed_texts([text])
            assert len(vectors) == 1
            return ("text", vectors[0])
        query = f"Query number {idx}"
        vec = provider.embed_query(query)
        return ("query", vec)

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(pool.map(worker, range(worker_count)))

    assert load_count == 1
    assert fake_model.overlap_detected is False
    assert fake_model.max_concurrent_calls == 1
    assert len(fake_model.calls) == worker_count

    for idx, (kind, vec) in enumerate(results):
        assert len(vec) == 384
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-5)
        expected_text = (
            f"Passage content number {idx}"
            if kind == "text"
            else f"{BGE_V15_QUERY_INSTRUCTION}Query number {idx}"
        )
        expected_vec = FakeSentenceTransformer(384).encode(
            [expected_text],
            normalize_embeddings=True,
        )[0].tolist()
        assert all(
            math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-6)
            for actual, expected in zip(vec, expected_vec, strict=True)
        )
