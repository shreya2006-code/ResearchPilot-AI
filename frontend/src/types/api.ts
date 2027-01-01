/**
 * Strict TypeScript mirrors of ResearchPilot AI backend API contracts.
 *
 * Source of truth:
 * - backend/app/api/health.py
 * - backend/app/api/schemas.py
 * - backend/app/models/document.py
 * - backend/app/llm/types.py
 * - backend/app/rag/retrieval_types.py
 * - backend/app/core/config.py
 */

export type DocumentStatus = "pending" | "processing" | "completed" | "failed";

export type IndexingStatus = "skipped" | "indexed" | "failed";

export type RetrievalMode = "hybrid" | "semantic" | "bm25";

export type AnswerStatus = "answered" | "partial" | "insufficient_evidence";

export const API_LIMITS = {
  maxUploadSizeBytes: 25 * 1024 * 1024,
  maxQueryLength: 2000,
  maxQuestionLength: 2000,
  maxQaDocumentIds: 100,
  defaultDocumentListLimit: 20,
  maxDocumentListLimit: 100,
  defaultRetrievalTopK: 10,
  maxRetrievalTopK: 50,
  rerankerCandidateLimit: 20,
  defaultQaTopK: 8,
} as const;

export interface HealthResponse {
  status: "ok";
  service: string;
  version: string;
}

export interface DatabaseHealthResponse {
  status: "ok" | "error";
  database: "connected" | "unavailable";
  detail?: string;
}

export interface DocumentUploadResponse {
  id: string;
  original_filename: string;
  status: DocumentStatus;
  page_count: number;
  file_size_bytes: number;
  content_type: string;
  sha256_hash: string;
  created_at: string;
  is_indexed: boolean;
  indexing_status: IndexingStatus;
  chunk_count: number;
  total_tokens: number;
  embedding_model: string | null;
  indexing_error: string | null;
}

export interface DocumentIndexResponse {
  document_id: string;
  status: "indexed";
  chunk_count: number;
  total_tokens: number;
  embedding_model: string;
  embedding_dimension: number;
  reindexed: boolean;
}

export interface DocumentDetailResponse {
  id: string;
  original_filename: string;
  status: DocumentStatus;
  page_count: number | null;
  file_size_bytes: number;
  content_type: string;
  sha256_hash: string;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  is_indexed: boolean;
  chunk_count: number;
  total_tokens: number;
  embedding_model: string | null;
}

export interface DocumentListResponse {
  items: DocumentDetailResponse[];
  total: number;
  limit: number;
  offset: number;
}

export interface DocumentDeleteResponse {
  document_id: string;
  original_filename: string;
  status: "deleted";
}

export interface PageProvenanceResponse {
  document_page_id: string;
  page_number: number;
  char_start: number;
  char_end: number;
}

export interface RetrievalSearchRequest {
  query: string;
  top_k?: number | null;
  document_ids?: string[] | null;
  mode?: RetrievalMode;
  rerank?: boolean | null;
}

export interface RetrievalHitResponse {
  rank: number;
  chunk_id: string;
  document_id: string;
  original_filename: string;
  chunk_index: number;
  content: string;
  token_count: number;
  page_start: number;
  page_end: number;
  page_spans: PageProvenanceResponse[];
  rrf_score: number;
  semantic_rank: number | null;
  semantic_score: number | null;
  bm25_rank: number | null;
  bm25_score: number | null;
  rerank_rank: number | null;
  rerank_score: number | null;
}

export interface RetrievalSearchResponse {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  total_results: number;
  reranked: boolean;
  rerank_model: string | null;
  results: RetrievalHitResponse[];
}

export interface QARequest {
  question: string;
  document_ids?: string[] | null;
  top_k?: number | null;
  mode?: RetrievalMode;
  rerank?: boolean | null;
  include_retrieved_chunks?: boolean;
}

export interface AnswerCitationResponse {
  source_label: string;
  document_id: string;
  chunk_id: string;
  original_filename: string;
  chunk_index: number;
  page_start: number;
  page_end: number;
  page_numbers: number[];
  page_spans: PageProvenanceResponse[];
  quote: string | null;
}

export interface TokenUsageResponse {
  prompt_tokens: number | null;
  completion_tokens: number | null;
  total_tokens: number | null;
}

export interface QAResponse {
  question: string;
  status: AnswerStatus;
  answer: string;
  citations: AnswerCitationResponse[];
  retrieval_mode: RetrievalMode;
  reranked: boolean;
  rerank_model: string | null;
  context_chunk_count: number;
  context_token_count: number;
  llm_provider: string | null;
  llm_model: string | null;
  usage: TokenUsageResponse | null;
  retrieved_chunks: RetrievalHitResponse[] | null;
}

export interface APIErrorResponse {
  detail: string;
  error_code: string;
  document_id?: string;
}

export interface FastAPIValidationErrorItem {
  loc: Array<string | number>;
  msg: string;
  type: string;
  input?: unknown;
}

export interface FastAPIValidationErrorResponse {
  detail: FastAPIValidationErrorItem[];
}
