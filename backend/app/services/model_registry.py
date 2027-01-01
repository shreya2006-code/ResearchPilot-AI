"""Process-wide, thread-safe lazy registry for shared NLP models and BM25 index.

Ensures indexing and retrieval share a single lazy-initialized instance of
``BAAI/bge-small-en-v1.5`` (and its fast tokenizer), a shared in-memory
``BM25Retriever`` corpus cache, and a shared lazy ``CrossEncoderReranker``
per process.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import TYPE_CHECKING

from app.core.config import Settings, get_settings
from app.rag.chunker import HuggingFaceTokenizer
from app.rag.embeddings import SentenceTransformerEmbeddingProvider

if TYPE_CHECKING:
    from app.llm.base import LLMProvider
    from app.rag.bm25_retriever import BM25Retriever
    from app.rag.reranker import CrossEncoderReranker
    from app.services.concurrency import DocumentLockManager

logger = logging.getLogger(__name__)

_registry_lock = threading.Lock()
_tokenizers: dict[str, HuggingFaceTokenizer] = {}
_embedding_providers: dict[
    tuple[str, int, int, bool, str | None],
    SentenceTransformerEmbeddingProvider,
] = {}
_bm25_retrievers: dict[tuple[float, float], BM25Retriever] = {}
_rerankers: dict[tuple[str, int, int, str | None], CrossEncoderReranker] = {}
_llm_providers: dict[
    tuple[str, str, float, int, float, str | None],
    LLMProvider,
] = {}
_document_lock_manager: DocumentLockManager | None = None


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


def get_shared_bm25_retriever(*, k1: float = 1.5, b: float = 0.75) -> BM25Retriever:
    """Return the process-shared BM25Retriever preserving its corpus cache across requests.

    Does not touch or initialize the embedding model.
    """
    if isinstance(k1, bool):
        raise ValueError("k1 must be a finite positive number, not bool.")
    if isinstance(b, bool):
        raise ValueError("b must be a finite number in [0.0, 1.0], not bool.")

    key = (float(k1), float(b))
    cached = _bm25_retrievers.get(key)
    if cached is not None:
        return cached

    with _registry_lock:
        cached = _bm25_retrievers.get(key)
        if cached is None:
            from app.rag.bm25_retriever import BM25Retriever

            cached = BM25Retriever(k1=k1, b=b)
            _bm25_retrievers[key] = cached
        return cached


def get_shared_reranker(settings: Settings | None = None) -> CrossEncoderReranker:
    """Return the process-shared lazy CrossEncoderReranker for the configured model.

    Creates only a lightweight wrapper; cross-encoder weights are not loaded
    until the first non-empty ``rerank()`` invocation.
    """
    resolved = settings if settings is not None else get_settings()
    model_name = resolved.reranker_model_name.strip()
    device = (
        resolved.reranker_device.strip() or None
        if resolved.reranker_device is not None
        else None
    )
    key = (
        model_name,
        resolved.reranker_batch_size,
        resolved.reranker_max_length,
        device,
    )

    cached = _rerankers.get(key)
    if cached is not None:
        return cached

    with _registry_lock:
        cached = _rerankers.get(key)
        if cached is None:
            from app.rag.reranker import CrossEncoderReranker

            cached = CrossEncoderReranker(
                model_name=model_name,
                batch_size=resolved.reranker_batch_size,
                max_length=resolved.reranker_max_length,
                device=device,
            )
            _rerankers[key] = cached
        return cached


def get_shared_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Return the process-shared lazy LLMProvider for the configured provider/model.

    Hashes any configured API key when building the cache key so raw secret
    values are never stored in registry dictionary keys.
    """
    resolved = settings if settings is not None else get_settings()
    provider_name = resolved.llm_provider.strip().lower()
    model_name = resolved.llm_model.strip()

    key_fingerprint: str | None = None
    if resolved.gemini_api_key is not None:
        raw_secret = resolved.gemini_api_key.get_secret_value().strip()
        if raw_secret:
            key_fingerprint = hashlib.sha256(raw_secret.encode("utf-8")).hexdigest()

    key = (
        provider_name,
        model_name,
        float(resolved.llm_temperature),
        resolved.llm_max_output_tokens,
        float(resolved.llm_timeout_seconds),
        key_fingerprint,
    )

    cached = _llm_providers.get(key)
    if cached is not None:
        return cached

    with _registry_lock:
        cached = _llm_providers.get(key)
        if cached is None:
            if provider_name == "gemini":
                from app.llm.gemini import GeminiLLMProvider

                cached = GeminiLLMProvider(
                    api_key=resolved.gemini_api_key,
                    model_name=model_name,
                    temperature=resolved.llm_temperature,
                    max_output_tokens=resolved.llm_max_output_tokens,
                    timeout_seconds=resolved.llm_timeout_seconds,
                )
            else:
                from app.llm.exceptions import LLMConfigurationError

                raise LLMConfigurationError(
                    f"Unsupported LLM provider configured: {provider_name!r}."
                )
            _llm_providers[key] = cached
        return cached


def get_shared_document_lock_manager() -> DocumentLockManager:
    """Return the process-shared per-document lock manager for indexing."""
    global _document_lock_manager

    cached = _document_lock_manager
    if cached is not None:
        return cached

    with _registry_lock:
        if _document_lock_manager is None:
            from app.services.concurrency import DocumentLockManager

            _document_lock_manager = DocumentLockManager()
        return _document_lock_manager


def _close_providers_safely(providers: list[LLMProvider]) -> None:
    """Close each provider independently, logging only safe class names on failure."""
    for provider in providers:
        close_fn = getattr(provider, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                logger.warning(
                    "Failed to close shared LLM provider %s cleanly (%s).",
                    type(provider).__name__,
                    type(exc).__name__,
                )


def close_shared_llm_providers() -> None:
    """Evict and close all cached LLM providers safely outside the registry lock."""
    with _registry_lock:
        providers = list(_llm_providers.values())
        _llm_providers.clear()

    _close_providers_safely(providers)


def clear_model_registry() -> None:
    """Clear all cached tokenizer, embedding, BM25, reranker, lock manager, and LLM instances."""
    global _document_lock_manager

    with _registry_lock:
        _tokenizers.clear()
        _embedding_providers.clear()
        _bm25_retrievers.clear()
        _rerankers.clear()
        _document_lock_manager = None
        providers = list(_llm_providers.values())
        _llm_providers.clear()

    _close_providers_safely(providers)
