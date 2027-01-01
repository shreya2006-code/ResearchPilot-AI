import {
  API_LIMITS,
  type QARequest,
  type QAResponse,
} from "../types/api";
import { ApiError, normalizeDocumentIds, requestJson } from "./client";

/**
 * Sends a grounded scientific question to `POST /api/v1/qa/ask`.
 *
 * Strictly constructs an allowlisted request payload to satisfy backend
 * `ConfigDict(extra="forbid")`, omits `document_ids` when querying the entire
 * corpus, and enforces client-side validation aligned with backend schemas.
 */
export function askQuestion(
  request: QARequest,
  signal?: AbortSignal,
): Promise<QAResponse> {
  const cleanedQuestion = request.question.trim();
  if (!cleanedQuestion) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_query",
      detail: "Question must not be blank.",
    });
  }
  if (cleanedQuestion.length > API_LIMITS.maxQuestionLength) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_query",
      detail: `Question must not exceed ${API_LIMITS.maxQuestionLength} characters.`,
    });
  }

  const payload: QARequest = {
    question: cleanedQuestion,
  };

  if (request.mode !== undefined) {
    payload.mode = request.mode;
  }

  if (request.top_k !== undefined && request.top_k !== null) {
    if (
      !Number.isInteger(request.top_k) ||
      request.top_k < 1 ||
      request.top_k > API_LIMITS.maxRetrievalTopK
    ) {
      throw new ApiError({
        status: 400,
        errorCode: "invalid_query",
        detail: `top_k must be an integer between 1 and ${API_LIMITS.maxRetrievalTopK}.`,
      });
    }
    if (
      request.rerank === true &&
      request.top_k > API_LIMITS.rerankerCandidateLimit
    ) {
      throw new ApiError({
        status: 400,
        errorCode: "invalid_query",
        detail: `top_k must not exceed ${API_LIMITS.rerankerCandidateLimit} when reranking is enabled.`,
      });
    }
    payload.top_k = request.top_k;
  }

  if (request.rerank !== undefined && request.rerank !== null) {
    payload.rerank = request.rerank;
  }

  if (request.include_retrieved_chunks !== undefined) {
    payload.include_retrieved_chunks = request.include_retrieved_chunks;
  }

  const normalizedDocIds = normalizeDocumentIds(request.document_ids);
  if (normalizedDocIds !== undefined) {
    if (normalizedDocIds.length > API_LIMITS.maxQaDocumentIds) {
      throw new ApiError({
        status: 400,
        errorCode: "invalid_query",
        detail: `At most ${API_LIMITS.maxQaDocumentIds} documents may be selected for a single question.`,
      });
    }
    payload.document_ids = normalizedDocIds;
  }

  return requestJson<QAResponse>("/api/v1/qa/ask", {
    method: "POST",
    body: payload,
    signal,
  });
}
