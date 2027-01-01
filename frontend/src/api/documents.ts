import {
  API_LIMITS,
  type DocumentDeleteResponse,
  type DocumentDetailResponse,
  type DocumentIndexResponse,
  type DocumentListResponse,
  type DocumentUploadResponse,
} from "../types/api";
import { ApiError, requestJson } from "./client";

export interface UploadDocumentOptions {
  autoIndex?: boolean;
  signal?: AbortSignal;
}

export interface ListDocumentsOptions {
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
}

export interface IndexDocumentOptions {
  forceReindex?: boolean;
  signal?: AbortSignal;
}

function assertPositiveInteger(
  value: number,
  field: string,
  max?: number,
): void {
  if (!Number.isInteger(value) || value < 1 || (max !== undefined && value > max)) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_client_request",
      detail:
        max !== undefined
          ? `${field} must be an integer between 1 and ${max}.`
          : `${field} must be a positive integer.`,
    });
  }
}

function assertNonNegativeInteger(value: number, field: string): void {
  if (!Number.isInteger(value) || value < 0) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_client_request",
      detail: `${field} must be a non-negative integer.`,
    });
  }
}

function assertDocumentId(documentId: string): string {
  const cleaned = documentId.trim();
  if (!cleaned) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_client_request",
      detail: "document_id must not be blank.",
    });
  }
  return cleaned;
}

export function uploadDocument(
  file: File,
  options: UploadDocumentOptions = {},
): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);

  return requestJson<DocumentUploadResponse>("/api/v1/documents/upload", {
    method: "POST",
    body: formData,
    query:
      options.autoIndex !== undefined
        ? { auto_index: options.autoIndex }
        : undefined,
    signal: options.signal,
  });
}

export function listDocuments(
  options: ListDocumentsOptions = {},
): Promise<DocumentListResponse> {
  if (options.limit !== undefined) {
    assertPositiveInteger(
      options.limit,
      "limit",
      API_LIMITS.maxDocumentListLimit,
    );
  }
  if (options.offset !== undefined) {
    assertNonNegativeInteger(options.offset, "offset");
  }

  return requestJson<DocumentListResponse>("/api/v1/documents", {
    method: "GET",
    query: {
      limit: options.limit,
      offset: options.offset,
    },
    signal: options.signal,
  });
}

export function getDocument(
  documentId: string,
  signal?: AbortSignal,
): Promise<DocumentDetailResponse> {
  const id = assertDocumentId(documentId);
  return requestJson<DocumentDetailResponse>(
    `/api/v1/documents/${encodeURIComponent(id)}`,
    {
      method: "GET",
      signal,
    },
  );
}

export function indexDocument(
  documentId: string,
  options: IndexDocumentOptions = {},
): Promise<DocumentIndexResponse> {
  const id = assertDocumentId(documentId);
  return requestJson<DocumentIndexResponse>(
    `/api/v1/documents/${encodeURIComponent(id)}/index`,
    {
      method: "POST",
      query:
        options.forceReindex !== undefined
          ? { force_reindex: options.forceReindex }
          : undefined,
      signal: options.signal,
    },
  );
}

export function deleteDocument(
  documentId: string,
  signal?: AbortSignal,
): Promise<DocumentDeleteResponse> {
  const id = assertDocumentId(documentId);
  return requestJson<DocumentDeleteResponse>(
    `/api/v1/documents/${encodeURIComponent(id)}`,
    {
      method: "DELETE",
      signal,
    },
  );
}
