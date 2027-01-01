import {
  API_LIMITS,
  type RetrievalSearchRequest,
  type RetrievalSearchResponse,
} from "../types/api";
import { ApiError, normalizeDocumentIds, requestJson } from "./client";

/**
 * Executes hybrid, semantic-only, or BM25-only chunk retrieval.
 *
 * Strictly constructs an allowlisted request payload to satisfy backend
 * `ConfigDict(extra="forbid")`, omits `document_ids` when searching the entire
 * corpus, and validates key backend limits before sending.
 */
export function searchDocuments(
  request: RetrievalSearchRequest,
  signal?: AbortSignal,
): Promise<RetrievalSearchResponse> {
  const cleanedQuery = request.query.trim();
  if (!cleanedQuery) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_query",
      detail: "Search query must not be blank.",
    });
  }
  if (cleanedQuery.length > API_LIMITS.maxQueryLength) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_query",
      detail: `Search query must not exceed ${API_LIMITS.maxQueryLength} characters.`,
    });
  }

  const payload: RetrievalSearchRequest = {
    query: cleanedQuery,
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

  const normalizedDocIds = normalizeDocumentIds(request.document_ids);
  if (normalizedDocIds !== undefined) {
    payload.document_ids = normalizedDocIds;
  }

  return requestJson<RetrievalSearchResponse>("/api/v1/retrieval/search", {
    method: "POST",
    body: payload,
    signal,
  });
}
