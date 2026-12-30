"""Hybrid, semantic, and BM25 retrieval API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.schemas import (
    APIErrorResponse,
    PageProvenanceResponse,
    RetrievalHitResponse,
    RetrievalSearchRequest,
    RetrievalSearchResponse,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.rag.semantic_retriever import SemanticRetriever
from app.services.exceptions import InvalidQueryError, RetrievalError
from app.services.hybrid_retrieval import MAX_CANDIDATE_K, HybridRetrievalService
from app.services.model_registry import (
    get_shared_bm25_retriever,
    get_shared_embedding_provider,
    get_shared_reranker,
)

router = APIRouter(prefix="/api/v1/retrieval", tags=["retrieval"])


def get_hybrid_retrieval_service(
    settings: Settings = Depends(get_settings),
) -> HybridRetrievalService:
    """Build a HybridRetrievalService backed by process-shared lazy dependencies.

    Both the embedding provider and cross-encoder reranker are lazy-initialized,
    so baseline, semantic-only, and BM25-only requests never load unused model
    weights while sharing singletons per process when enabled.
    """
    embedding_provider = get_shared_embedding_provider(settings)
    semantic_retriever = SemanticRetriever(
        embedding_provider,
        hnsw_ef_search=settings.retrieval_hnsw_ef_search,
    )
    bm25_retriever = get_shared_bm25_retriever()
    reranker = get_shared_reranker(settings)
    return HybridRetrievalService(
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        reranker=reranker,
        rerank_enabled_by_default=settings.reranker_enabled,
        rerank_candidate_limit=settings.reranker_candidate_limit,
        default_top_k=settings.retrieval_default_top_k,
        max_top_k=settings.retrieval_max_top_k,
        candidate_multiplier=settings.retrieval_candidate_multiplier,
        max_candidate_k=max(
            MAX_CANDIDATE_K,
            settings.retrieval_max_top_k,
            settings.reranker_candidate_limit,
        ),
        rrf_k=settings.retrieval_rrf_k,
    )


def _error_response(
    *,
    status_code: int,
    detail: str,
    error_code: str,
) -> JSONResponse:
    payload = APIErrorResponse(detail=detail, error_code=error_code)
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json", exclude_none=True),
    )


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": APIErrorResponse,
            "description": "Invalid query, top_k, mode, or document_ids filter.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Internal retrieval or database execution failure.",
        },
    },
    summary="Search indexed scientific document chunks",
)
async def search_documents(
    payload: RetrievalSearchRequest,
    db: Session = Depends(get_db),
    retrieval_service: HybridRetrievalService = Depends(get_hybrid_retrieval_service),
) -> RetrievalSearchResponse | JSONResponse:
    """Run hybrid (pgvector + BM25 + RRF), semantic-only, or BM25-only retrieval.

    Offloads the entire synchronous retrieval workflow to a single worker thread
    so the FastAPI event loop remains responsive and the SQLAlchemy Session is
    never shared across concurrent threads.
    """
    try:
        result = await run_in_threadpool(
            retrieval_service.search,
            db,
            payload.query,
            top_k=payload.top_k,
            document_ids=payload.document_ids,
            mode=payload.mode,
            rerank=payload.rerank,
        )
    except InvalidQueryError as exc:
        return _error_response(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
            error_code="invalid_query",
        )
    except RetrievalError:
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to execute document retrieval.",
            error_code="retrieval_failed",
        )

    return RetrievalSearchResponse(
        query=result.query,
        mode=result.mode,
        top_k=result.top_k,
        total_results=result.total_results,
        reranked=result.reranked,
        rerank_model=result.rerank_model,
        results=[
            RetrievalHitResponse(
                rank=hit.rank,
                chunk_id=hit.chunk.chunk_id,
                document_id=hit.chunk.document_id,
                original_filename=hit.chunk.original_filename,
                chunk_index=hit.chunk.chunk_index,
                content=hit.chunk.content,
                token_count=hit.chunk.token_count,
                page_start=hit.chunk.page_start,
                page_end=hit.chunk.page_end,
                page_spans=[
                    PageProvenanceResponse(
                        document_page_id=span.document_page_id,
                        page_number=span.page_number,
                        char_start=span.char_start,
                        char_end=span.char_end,
                    )
                    for span in hit.chunk.page_spans
                ],
                rrf_score=hit.rrf_score,
                semantic_rank=hit.semantic_rank,
                semantic_score=hit.semantic_score,
                bm25_rank=hit.bm25_rank,
                bm25_score=hit.bm25_score,
                rerank_rank=hit.rerank_rank,
                rerank_score=hit.rerank_score,
            )
            for hit in result.hits
        ],
    )
