"""Retrieval-augmented generation (RAG) chunking and embedding primitives."""

from app.rag.chunker import (
    ChunkPageSpan,
    HuggingFaceTokenizer,
    PageTextInput,
    TextChunk,
    TokenAwareChunker,
    TokenizerProtocol,
)
from app.rag.embeddings import (
    EmbeddingGenerationError,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    validate_embedding_vectors,
)

__all__ = [
    "ChunkPageSpan",
    "EmbeddingGenerationError",
    "EmbeddingProvider",
    "HuggingFaceTokenizer",
    "PageTextInput",
    "SentenceTransformerEmbeddingProvider",
    "TextChunk",
    "TokenAwareChunker",
    "TokenizerProtocol",
    "validate_embedding_vectors",
]
