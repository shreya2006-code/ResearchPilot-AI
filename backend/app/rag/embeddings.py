"""Sentence Transformer embedding generation with lazy loading and strict validation."""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Sequence
from typing import Any, Protocol

logger = logging.getLogger(__name__)

BGE_V15_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingGenerationError(Exception):
    """Raised when embedding generation fails or returns invalid vectors."""


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers compatible with pgvector storage."""

    @property
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Expected dimensionality of generated embedding vectors."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate validated embedding vectors for a sequence of passages."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Generate a validated embedding vector for a search query."""
        ...


def validate_embedding_vectors(
    raw_vectors: Any,
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    """Validate vector count, dimensionality, and finite float values.

    Converts NumPy arrays or nested sequences into plain ``list[list[float]]``
    instances suitable for ``pgvector.sqlalchemy.Vector``.
    """
    if hasattr(raw_vectors, "tolist"):
        vectors_list = raw_vectors.tolist()
    else:
        vectors_list = list(raw_vectors)

    if len(vectors_list) != expected_count:
        raise EmbeddingGenerationError(
            f"Expected {expected_count} embedding vectors, received {len(vectors_list)}."
        )

    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors_list):
        if hasattr(vec, "tolist"):
            vec_values = vec.tolist()
        else:
            vec_values = list(vec)

        if len(vec_values) != expected_dimension:
            raise EmbeddingGenerationError(
                f"Embedding vector at index {idx} has dimension {len(vec_values)}, "
                f"expected {expected_dimension}."
            )

        converted: list[float] = []
        for component in vec_values:
            value = float(component)
            if not math.isfinite(value):
                raise EmbeddingGenerationError(
                    f"Embedding vector at index {idx} contains non-finite values."
                )
            converted.append(value)

        validated.append(converted)

    return validated


class SentenceTransformerEmbeddingProvider:
    """Lazy, thread-safe Sentence Transformers embedding provider.

    Defers importing PyTorch / SentenceTransformer and loading model weights
    until the first embedding call so application startup and unit tests remain fast.
    """

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        device: str | None = None,
        query_instruction: str | None = None,
        model_loader: Callable[[], Any] | None = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._normalize_embeddings = normalize_embeddings
        self._device = device
        self._model_loader = model_loader
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

        if query_instruction is not None:
            self._query_instruction = query_instruction
        elif "bge-" in model_name.lower() and "en-v1.5" in model_name.lower():
            self._query_instruction = BGE_V15_QUERY_INSTRUCTION
        else:
            self._query_instruction = ""

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        """Return whether the underlying model has been initialized."""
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
                    from sentence_transformers import SentenceTransformer

                    kwargs: dict[str, Any] = {}
                    if self._device is not None:
                        kwargs["device"] = self._device
                    loaded = SentenceTransformer(self._model_name, **kwargs)

                reported_dim = (
                    loaded.get_sentence_embedding_dimension()
                    if hasattr(loaded, "get_sentence_embedding_dimension")
                    else None
                )
                if reported_dim is not None and int(reported_dim) != self._dimension:
                    raise EmbeddingGenerationError(
                        f"Configured dimension {self._dimension} does not match "
                        f"model dimension {reported_dim}."
                    )
                self._model = loaded
            except EmbeddingGenerationError:
                raise
            except Exception as exc:
                logger.error("Failed to load embedding model (%s).", type(exc).__name__)
                raise EmbeddingGenerationError(
                    "Failed to initialize the embedding model."
                ) from exc

        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode passages in batches, returning validated L2-normalized vectors."""
        if not texts:
            return []

        payload = list(texts)
        if any(not text or not text.strip() for text in payload):
            raise EmbeddingGenerationError(
                "Cannot generate embeddings for empty or whitespace-only text."
            )

        model = self._get_model()
        try:
            with self._inference_lock:
                raw_vectors = model.encode(
                    payload,
                    batch_size=self._batch_size,
                    normalize_embeddings=self._normalize_embeddings,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        except EmbeddingGenerationError:
            raise
        except Exception as exc:
            logger.error("Embedding inference failed (%s).", type(exc).__name__)
            raise EmbeddingGenerationError(
                "Failed to generate embeddings for document chunks."
            ) from exc

        return validate_embedding_vectors(
            raw_vectors,
            expected_count=len(payload),
            expected_dimension=self._dimension,
        )

    def embed_query(self, query: str) -> list[float]:
        """Encode a single search query (applying model-specific query prefix if configured)."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingGenerationError("Cannot generate embedding for an empty query.")

        prefixed = f"{self._query_instruction}{cleaned}"
        vectors = self.embed_texts([prefixed])
        return vectors[0]
