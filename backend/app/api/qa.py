"""Grounded scientific question-answering API endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.api.retrieval import get_hybrid_retrieval_service
from app.api.schemas import (
    AnswerCitationResponse,
    APIErrorResponse,
    PageProvenanceResponse,
    QARequest,
    QAResponse,
    RetrievalHitResponse,
    TokenUsageResponse,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.llm.exceptions import (
    LLMConfigurationError,
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseParseError,
    LLMTimeoutError,
)
from app.rag.context_builder import ContextBuilder
from app.rag.prompt_builder import GroundedPromptBuilder
from app.services.answer_generation import AnswerGenerationService
from app.services.exceptions import InvalidQueryError, RetrievalError
from app.services.hybrid_retrieval import HybridRetrievalService
from app.services.model_registry import get_shared_llm_provider

router = APIRouter(prefix="/api/v1/qa", tags=["qa"])


def get_answer_generation_service(
    settings: Settings = Depends(get_settings),
    retrieval_service: HybridRetrievalService = Depends(get_hybrid_retrieval_service),
) -> AnswerGenerationService:
    """Build an AnswerGenerationService backed by shared retrieval and lazy LLM provider."""
    llm_provider = get_shared_llm_provider(settings)
    context_builder = ContextBuilder(
        max_chunks=settings.qa_max_context_chunks,
        max_tokens=settings.qa_max_context_tokens,
    )
    return AnswerGenerationService(
        retrieval_service=retrieval_service,
        llm_provider=llm_provider,
        context_builder=context_builder,
        prompt_builder=GroundedPromptBuilder(),
        default_top_k=settings.qa_default_top_k,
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
    "/ask",
    response_model=QAResponse,
    response_model_exclude_none=False,
    status_code=status.HTTP_200_OK,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "model": APIErrorResponse,
            "description": "Invalid question, top_k, mode, rerank, or document_ids filter.",
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {
            "model": APIErrorResponse,
            "description": "Upstream LLM provider rate limit exceeded.",
        },
        status.HTTP_500_INTERNAL_SERVER_ERROR: {
            "model": APIErrorResponse,
            "description": "Internal retrieval execution failure.",
        },
        status.HTTP_502_BAD_GATEWAY: {
            "model": APIErrorResponse,
            "description": "Upstream LLM provider error or invalid model output.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": APIErrorResponse,
            "description": "LLM provider is not configured or unavailable.",
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "model": APIErrorResponse,
            "description": "Upstream LLM provider request timed out.",
        },
    },
    summary="Answer a scientific research question grounded in indexed documents",
)
async def ask_question(
    payload: QARequest,
    db: Session = Depends(get_db),
    answer_service: AnswerGenerationService = Depends(get_answer_generation_service),
) -> QAResponse | JSONResponse:
    """Retrieve relevant passages and generate a grounded answer with verified citations.

    Executes synchronous DB retrieval first, releases the SQLAlchemy session back
    to the connection pool before external network I/O, and runs synchronous LLM
    generation off the FastAPI event loop via ``run_in_threadpool``.
    """
    try:
        retrieval_result = await run_in_threadpool(
            answer_service.retrieve_for_question,
            db,
            payload.question,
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

    # Release the database connection before potentially slow external LLM I/O.
    if hasattr(db, "close"):
        await run_in_threadpool(db.close)

    try:
        result = await run_in_threadpool(
            answer_service.generate_from_retrieval,
            retrieval_result,
        )
    except LLMConfigurationError:
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The answer generation service is not properly configured.",
            error_code="llm_not_configured",
        )
    except LLMRateLimitError:
        return _error_response(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Answer generation is temporarily rate-limited. Please retry shortly.",
            error_code="llm_rate_limited",
        )
    except LLMTimeoutError:
        return _error_response(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Answer generation timed out while waiting for the language model.",
            error_code="llm_timeout",
        )
    except LLMResponseParseError:
        return _error_response(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The language model returned an invalid response format.",
            error_code="llm_invalid_response",
        )
    except (LLMProviderError, LLMError):
        return _error_response(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate an answer from the language model provider.",
            error_code="llm_provider_error",
        )

    retrieved_chunks_payload: list[RetrievalHitResponse] | None = None
    if payload.include_retrieved_chunks:
        retrieved_chunks_payload = [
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
            for hit in result.retrieved_hits
        ]

    usage_payload = (
        TokenUsageResponse(
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            total_tokens=result.usage.total_tokens,
        )
        if result.usage is not None
        else None
    )

    return QAResponse(
        question=result.question,
        status=result.status,
        answer=result.answer,
        citations=[
            AnswerCitationResponse(
                source_label=cit.source_label,
                document_id=cit.document_id,
                chunk_id=cit.chunk_id,
                original_filename=cit.original_filename,
                chunk_index=cit.chunk_index,
                page_start=cit.page_start,
                page_end=cit.page_end,
                page_numbers=list(cit.page_numbers),
                page_spans=[
                    PageProvenanceResponse(
                        document_page_id=span.document_page_id,
                        page_number=span.page_number,
                        char_start=span.char_start,
                        char_end=span.char_end,
                    )
                    for span in cit.page_spans
                ],
                quote=cit.quote,
            )
            for cit in result.citations
        ],
        retrieval_mode=result.retrieval_mode,
        reranked=result.reranked,
        rerank_model=result.rerank_model,
        context_chunk_count=result.context_chunk_count,
        context_token_count=result.context_token_count,
        llm_provider=result.llm_provider,
        llm_model=result.llm_model,
        usage=usage_payload,
        retrieved_chunks=retrieved_chunks_payload,
    )
