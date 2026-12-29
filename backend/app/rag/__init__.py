"""Retrieval-augmented generation (RAG) chunking, embedding, and retrieval primitives."""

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
from app.rag.retrieval_types import (
    HybridSearchHit,
    PageProvenance,
    RankedChunk,
    RetrievalMode,
    RetrievalSource,
    RetrievedChunk,
)
from app.rag.rrf import DEFAULT_RRF_K, reciprocal_rank_fusion

__all__ = [
    "ChunkPageSpan",
    "DEFAULT_RRF_K",
    "EmbeddingGenerationError",
    "EmbeddingProvider",
    "HuggingFaceTokenizer",
    "HybridSearchHit",
    "PageProvenance",
    "PageTextInput",
    "RankedChunk",
    "RetrievalMode",
    "RetrievalSource",
    "RetrievedChunk",
    "SentenceTransformerEmbeddingProvider",
    "TextChunk",
    "TokenAwareChunker",
    "TokenizerProtocol",
    "reciprocal_rank_fusion",
    "validate_embedding_vectors",
]
