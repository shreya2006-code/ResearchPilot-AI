"""CPU-friendly cross-encoder reranking with lazy loading and strict validation."""

from __future__ import annotations

import logging
import math
import numbers
import threading
import uuid
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from app.rag.retrieval_types import HybridSearchHit

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankingError(Exception):
    """Raised when cross-encoder initialization, scoring, or validation fails."""


class RerankerProtocol(Protocol):
    """Protocol for second-stage rerankers operating on HybridSearchHit candidates."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying reranker model."""
        ...

    def rerank(
        self,
        query: str,
        candidates: Sequence[HybridSearchHit],
        *,
        top_k: int | None = None,
    ) -> list[HybridSearchHit]:
        """Score and deterministically reorder candidates, preserving prior metadata."""
        ...


def validate_rerank_scores(
    raw_scores: Any,
    *,
    expected_count: int,
) -> list[float]:
    """Validate cross-encoder score output count, types, and finiteness.

    Converts NumPy arrays or Python sequences of numeric logits into plain
    ``list[float]``. Unbounded positive and negative logits are permitted;
    booleans, nested sequences, NaN, and +/-Inf are rejected.
    """
    if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0:
        raise ValueError("expected_count must be a non-negative integer.")

    if hasattr(raw_scores, "tolist"):
        unwrapped = raw_scores.tolist()
    else:
        unwrapped = raw_scores

    if isinstance(unwrapped, (str, bytes)) or not isinstance(unwrapped, Sequence):
        raise RerankingError(
            "Cross-encoder model returned a non-sequence score payload."
        )

    scores_list = list(unwrapped)
    if len(scores_list) != expected_count:
        raise RerankingError(
            f"Expected {expected_count} reranker scores, received {len(scores_list)}."
        )

    validated: list[float] = []
    for idx, raw_value in enumerate(scores_list):
        if isinstance(raw_value, bool) or not isinstance(raw_value, numbers.Real):
            raise RerankingError(
                f"Reranker score at index {idx} must be a real numeric scalar."
            )
        value = float(raw_value)
        if not math.isfinite(value):
            raise RerankingError(
                f"Reranker score at index {idx} is non-finite ({value!r})."
            )
        validated.append(value)

    return validated


class CrossEncoderReranker:
    """Lazy, thread-safe Sentence Transformers CrossEncoder reranker.

    Defers importing PyTorch / CrossEncoder and loading model weights until the
    first non-empty ``rerank()`` invocation so startup, baseline retrieval, and
    offline unit tests incur zero model overhead.
    """

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_RERANKER_MODEL,
        batch_size: int = 16,
        max_length: int = 512,
        device: str | None = None,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be an integer >= 1.")
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
            raise ValueError("max_length must be an integer >= 1.")
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise ValueError("device must be None or a non-empty string.")

        self._model_name = model_name.strip()
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = device.strip() if device is not None else None
        self._model_loader = model_loader
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying CrossEncoder weights have been initialized."""
        return self._model is not None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            try:
                if self._model_loader is not None:
                    loaded = self._model_loader()
                else:
                    from sentence_transformers import CrossEncoder

                    kwargs: dict[str, Any] = {"max_length": self._max_length}
                    if self._device is not None:
                        kwargs["device"] = self._device
                    loaded = CrossEncoder(self._model_name, **kwargs)

                if loaded is None or not hasattr(loaded, "predict"):
                    raise RerankingError(
                        "Initialized reranker object does not expose a predict() method."
                    )
                num_labels = getattr(loaded, "num_labels", None)
                if num_labels is not None:
                    if (
                        isinstance(num_labels, bool)
                        or not isinstance(num_labels, numbers.Integral)
                        or int(num_labels) != 1
                    ):
                        raise RerankingError(
                            "Cross-encoder reranker requires a single-label model "
                            f"(num_labels=1), got {num_labels!r}."
                        )
                self._model = loaded
            except RerankingError:
                raise
            except Exception as exc:
                logger.error(
                    "Failed to load cross-encoder reranker model (%s).",
                    type(exc).__name__,
                )
                raise RerankingError(
                    "Failed to initialize the cross-encoder reranker model."
                ) from exc

        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[HybridSearchHit],
        *,
        top_k: int | None = None,
    ) -> list[HybridSearchHit]:
        """Score query-passage pairs in batches and return deterministically reordered hits.

        Preserves each candidate's ``chunk``, ``rrf_score``, ``semantic_rank``,
        ``semantic_score``, ``bm25_rank``, and ``bm25_score`` while assigning new
        ``rank``, ``rerank_rank``, and ``rerank_score`` values. Does not mutate
        ``candidates``.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError("top_k must be None or an integer >= 1.")

        cleaned_query = query.strip()
        candidate_list = list(candidates)
        if not candidate_list:
            return []

        seen_chunk_ids: set[uuid.UUID] = set()
        for hit in candidate_list:
            chunk_id = hit.chunk.chunk_id
            if chunk_id in seen_chunk_ids:
                raise ValueError(
                    f"Duplicate chunk_id '{chunk_id}' in reranker candidates."
                )
            seen_chunk_ids.add(chunk_id)

        pairs = [(cleaned_query, hit.chunk.content) for hit in candidate_list]
        model = self._get_model()

        try:
            with self._inference_lock:
                raw_scores = model.predict(
                    pairs,
                    batch_size=self._batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        except RerankingError:
            raise
        except Exception as exc:
            logger.error(
                "Cross-encoder reranking inference failed (%s).",
                type(exc).__name__,
            )
            raise RerankingError(
                "Failed to score retrieval candidates with the cross-encoder model."
            ) from exc

        scores = validate_rerank_scores(raw_scores, expected_count=len(candidate_list))

        scored_candidates = list(zip(candidate_list, scores, strict=True))
        scored_candidates.sort(
            key=lambda item: (
                -item[1],
                -item[0].rrf_score,
                item[0].rank,
                str(item[0].chunk.chunk_id),
            )
        )

        if top_k is not None:
            scored_candidates = scored_candidates[:top_k]

        return [
            HybridSearchHit(
                chunk=hit.chunk,
                rank=final_rank,
                rrf_score=hit.rrf_score,
                semantic_rank=hit.semantic_rank,
                semantic_score=hit.semantic_score,
                bm25_rank=hit.bm25_rank,
                bm25_score=hit.bm25_score,
                rerank_rank=final_rank,
                rerank_score=score,
            )
            for final_rank, (hit, score) in enumerate(scored_candidates, start=1)
        ]
