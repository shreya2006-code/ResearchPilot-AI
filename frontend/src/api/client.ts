import type {
  APIErrorResponse,
  FastAPIValidationErrorItem,
  FastAPIValidationErrorResponse,
} from "../types/api";

export type QueryParamValue = string | number | boolean | null | undefined;

export interface ApiRequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  query?: Record<string, QueryParamValue>;
  signal?: AbortSignal;
  headers?: Record<string, string>;
  baseUrl?: string;
}

export interface ApiErrorOptions {
  status: number;
  errorCode: string;
  detail: string;
  documentId?: string;
  validationErrors?: FastAPIValidationErrorItem[];
  cause?: unknown;
}

export class ApiError extends Error {
  public readonly status: number;
  public readonly errorCode: string;
  public readonly detail: string;
  public readonly documentId?: string;
  public readonly validationErrors?: FastAPIValidationErrorItem[];

  constructor(options: ApiErrorOptions) {
    super(options.detail);
    this.name = "ApiError";
    this.status = options.status;
    this.errorCode = options.errorCode;
    this.detail = options.detail;
    this.documentId = options.documentId;
    this.validationErrors = options.validationErrors;
    if (options.cause !== undefined) {
      (this as Error & { cause?: unknown }).cause = options.cause;
    }
  }
}

export function isAbortError(error: unknown): boolean {
  return (
    (error instanceof DOMException && error.name === "AbortError") ||
    (error instanceof Error && error.name === "AbortError")
  );
}

export function getApiBaseUrl(override?: string): string {
  const raw =
    override !== undefined
      ? override
      : (import.meta.env.VITE_API_BASE_URL ?? "");
  const trimmed = raw.trim();
  if (!trimmed) {
    return "";
  }

  if (trimmed.startsWith("/")) {
    if (
      trimmed.startsWith("//") ||
      trimmed.startsWith("/\\") ||
      trimmed.includes("\\") ||
      trimmed.includes("?") ||
      trimmed.includes("#") ||
      /\s/.test(trimmed)
    ) {
      throw new ApiError({
        status: 400,
        errorCode: "invalid_configuration",
        detail:
          "API base URL must be a same-origin relative path or an http(s) URL.",
      });
    }
    return trimmed.replace(/\/+$/, "");
  }

  if (trimmed.includes("?") || trimmed.includes("#")) {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_configuration",
      detail:
        "API base URL must not contain query strings or URL fragments.",
    });
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_configuration",
      detail:
        "API base URL must be a same-origin relative path or an http(s) URL.",
    });
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_configuration",
      detail: "API base URL only supports http:// and https:// protocols.",
    });
  }

  if (parsed.username !== "" || parsed.password !== "") {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_configuration",
      detail: "API base URL must not contain embedded credentials.",
    });
  }

  if (parsed.search !== "" || parsed.hash !== "") {
    throw new ApiError({
      status: 400,
      errorCode: "invalid_configuration",
      detail:
        "API base URL must not contain query strings or URL fragments.",
    });
  }

  return `${parsed.origin}${parsed.pathname.replace(/\/+$/, "")}`;
}

export function buildApiUrl(
  path: string,
  query?: Record<string, QueryParamValue>,
  baseUrlOverride?: string,
): string {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const base = getApiBaseUrl(baseUrlOverride);
  let url = `${base}${normalizedPath}`;

  if (query) {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined && value !== null) {
        params.append(key, String(value));
      }
    }
    const qs = params.toString();
    if (qs) {
      url = `${url}?${qs}`;
    }
  }

  return url;
}

export function normalizeDocumentIds(
  documentIds?: readonly string[] | null,
): string[] | undefined {
  if (!documentIds || documentIds.length === 0) {
    return undefined;
  }

  const seen = new Set<string>();
  const normalized: string[] = [];
  for (const id of documentIds) {
    if (typeof id !== "string" || !id.trim()) {
      throw new ApiError({
        status: 400,
        errorCode: "invalid_query",
        detail: "document_ids must not contain blank or empty document IDs.",
      });
    }
    const trimmed = id.trim();
    if (!seen.has(trimmed)) {
      seen.add(trimmed);
      normalized.push(trimmed);
    }
  }

  return normalized;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isAPIErrorResponse(payload: unknown): payload is APIErrorResponse {
  return (
    isRecord(payload) &&
    typeof payload.detail === "string" &&
    typeof payload.error_code === "string"
  );
}

function isFastAPIValidationErrorResponse(
  payload: unknown,
): payload is FastAPIValidationErrorResponse {
  if (!isRecord(payload) || !Array.isArray(payload.detail)) {
    return false;
  }
  return payload.detail.every(
    (item) =>
      isRecord(item) &&
      Array.isArray(item.loc) &&
      typeof item.msg === "string" &&
      typeof item.type === "string",
  );
}

function formatValidationSummary(items: FastAPIValidationErrorItem[]): string {
  if (items.length === 0) {
    return "Request validation failed.";
  }

  const formatted = items.slice(0, 3).map((item) => {
    const fieldParts = item.loc.filter(
      (part) => part !== "body" && part !== "query" && part !== "path",
    );
    const field = fieldParts.length > 0 ? `${fieldParts.join(".")}: ` : "";
    return `${field}${item.msg}`;
  });

  const suffix = items.length > 3 ? ` (+${items.length - 3} more)` : "";
  return `${formatted.join("; ")}${suffix}`;
}

function defaultStatusMessage(status: number): string {
  if (status >= 500) {
    return "An unexpected server error occurred. Please try again.";
  }
  if (status === 404) {
    return "The requested resource was not found.";
  }
  if (status === 413) {
    return "The uploaded file exceeds the maximum allowed size.";
  }
  if (status === 429) {
    return "Too many requests. Please wait and try again.";
  }
  return `Request failed with HTTP status ${status}.`;
}

export async function parseErrorResponse(response: Response): Promise<ApiError> {
  const status = response.status;
  let payload: unknown = null;

  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.toLowerCase().includes("application/json")) {
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
  } else {
    try {
      const text = await response.text();
      if (text.trim().startsWith("{")) {
        payload = JSON.parse(text);
      }
    } catch {
      payload = null;
    }
  }

  if (isAPIErrorResponse(payload)) {
    return new ApiError({
      status,
      errorCode: payload.error_code,
      detail: payload.detail,
      documentId:
        typeof payload.document_id === "string"
          ? payload.document_id
          : undefined,
    });
  }

  if (status === 422 && isFastAPIValidationErrorResponse(payload)) {
    return new ApiError({
      status,
      errorCode: "validation_error",
      detail: formatValidationSummary(payload.detail),
      validationErrors: payload.detail,
    });
  }

  if (
    isRecord(payload) &&
    typeof payload.detail === "string" &&
    status < 500
  ) {
    return new ApiError({
      status,
      errorCode: "http_error",
      detail: payload.detail,
    });
  }

  // Never expose raw internal server text/HTML/stack traces on unexpected 5xx responses.
  return new ApiError({
    status,
    errorCode: status >= 500 ? "server_error" : "http_error",
    detail: defaultStatusMessage(status),
  });
}

export async function requestJson<T>(
  path: string,
  options: ApiRequestOptions = {},
): Promise<T> {
  const {
    method = "GET",
    body,
    query,
    signal,
    headers: customHeaders,
    baseUrl,
  } = options;

  const url = buildApiUrl(path, query, baseUrl);
  const headers = new Headers(customHeaders);
  headers.set("Accept", "application/json");

  let requestBody: BodyInit | undefined;
  if (body instanceof FormData) {
    // Let the browser/runtime set the multipart boundary automatically.
    headers.delete("Content-Type");
    requestBody = body;
  } else if (body !== undefined) {
    headers.set("Content-Type", "application/json");
    requestBody = JSON.stringify(body);
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers,
      body: requestBody,
      signal,
    });
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    throw new ApiError({
      status: 0,
      errorCode: "network_error",
      detail: "Unable to connect to the ResearchPilot API server.",
      cause: error,
    });
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  try {
    return (await response.json()) as T;
  } catch (error) {
    throw new ApiError({
      status: response.status,
      errorCode: "invalid_response",
      detail: "Received an invalid JSON response from the API server.",
      cause: error,
    });
  }
}
