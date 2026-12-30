"""Retrieval-augmented generation (RAG) chunking, embedding, and retrieval primitives."""

from app.rag.bm25_retriever import BM25Retriever, tokenize_scientific_text
from app.rag.chunker import (
    ChunkPageSpan,
    HuggingFaceTokenizer,
    PageTextInput,
    TextChunk,
    TokenAwareChunker,
    TokenizerProtocol,
)
from app.rag.context_builder import BuiltContext, ContextBuilder, ContextSource
from app.rag.embeddings import (
    EmbeddingGenerationError,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    validate_embedding_vectors,
)
from app.rag.prompt_builder import (
    GROUNDED_SYSTEM_PROMPT,
    GroundedPrompt,
    GroundedPromptBuilder,
)
from app.rag.reranker import (
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    RerankerProtocol,
    RerankingError,
    validate_rerank_scores,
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
from app.rag.semantic_retriever import MAX_HNSW_EF_SEARCH, SemanticRetriever

__all__ = [
    "BM25Retriever",
    "BuiltContext",
    "ChunkPageSpan",
    "ContextBuilder",
    "ContextSource",
    "CrossEncoderReranker",
    "DEFAULT_RERANKER_MODEL",
    "DEFAULT_RRF_K",
    "EmbeddingGenerationError",
    "EmbeddingProvider",
    "GROUNDED_SYSTEM_PROMPT",
    "GroundedPrompt",
    "GroundedPromptBuilder",
    "HuggingFaceTokenizer",
    "HybridSearchHit",
    "MAX_HNSW_EF_SEARCH",
    "PageProvenance",
    "PageTextInput",
    "RankedChunk",
    "RerankerProtocol",
    "RerankingError",
    "RetrievalMode",
    "RetrievalSource",
    "RetrievedChunk",
    "SemanticRetriever",
    "SentenceTransformerEmbeddingProvider",
    "TextChunk",
    "TokenAwareChunker",
    "TokenizerProtocol",
    "reciprocal_rank_fusion",
    "tokenize_scientific_text",
    "validate_embedding_vectors",
    "validate_rerank_scores",
]
