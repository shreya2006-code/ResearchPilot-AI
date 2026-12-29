"""Process-wide, thread-safe lazy registry for shared tokenizer and embedding models.

Ensures indexing and retrieval share a single lazy-initialized instance of
``BAAI/bge-small-en-v1.5`` (and its fast tokenizer) per process instead of
loading duplicate model weights into memory.
"""

from __future__ import annotations

import threading

from app.core.config import Settings, get_settings
from app.rag.chunker import HuggingFaceTokenizer
from app.rag.embeddings import SentenceTransformerEmbeddingProvider

_registry_lock = threading.Lock()
_tokenizers: dict[str, HuggingFaceTokenizer] = {}
_embedding_providers: dict[
    tuple[str, int, int, bool, str | None],
    SentenceTransformerEmbeddingProvider,
] = {}


def get_shared_tokenizer(settings: Settings | None = None) -> HuggingFaceTokenizer:
    """Return the process-shared lazy HuggingFaceTokenizer for the configured model."""
    resolved = settings if settings is not None else get_settings()
    key = resolved.embedding_model_name

    cached = _tokenizers.get(key)
    if cached is not None:
        return cached

    with _registry_lock:
        cached = _tokenizers.get(key)
        if cached is None:
            cached = HuggingFaceTokenizer(resolved.embedding_model_name)
            _tokenizers[key] = cached
        return cached


def get_shared_embedding_provider(
    settings: Settings | None = None,
) -> SentenceTransformerEmbeddingProvider:
    """Return the process-shared lazy SentenceTransformerEmbeddingProvider."""
    resolved = settings if settings is not None else get_settings()
    key = (
        resolved.embedding_model_name,
        resolved.embedding_dimension,
        resolved.embedding_batch_size,
        resolved.embedding_normalize,
        resolved.embedding_device,
    )

    cached = _embedding_providers.get(key)
    if cached is not None:
        return cached

    with _registry_lock:
        cached = _embedding_providers.get(key)
        if cached is None:
            cached = SentenceTransformerEmbeddingProvider(
                model_name=resolved.embedding_model_name,
                dimension=resolved.embedding_dimension,
                batch_size=resolved.embedding_batch_size,
                normalize_embeddings=resolved.embedding_normalize,
                device=resolved.embedding_device,
            )
            _embedding_providers[key] = cached
        return cached


def clear_model_registry() -> None:
    """Clear cached tokenizer and embedding provider instances (for tests or shutdown)."""
    with _registry_lock:
        _tokenizers.clear()
        _embedding_providers.clear()
