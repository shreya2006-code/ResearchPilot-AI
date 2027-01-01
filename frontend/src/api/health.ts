import type { DatabaseHealthResponse, HealthResponse } from "../types/api";
import { ApiError, buildApiUrl, isAbortError, requestJson } from "./client";

export interface SystemHealthSnapshot {
  api: HealthResponse | null;
  apiError: string | null;
  database: DatabaseHealthResponse | null;
  databaseError: string | null;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", {
    method: "GET",
    signal,
  });
}

/**
 * Queries `/health/db`.
 *
 * The backend intentionally returns HTTP 503 with a structured
 * `DatabaseHealthResponse` (`{ status: "error", database: "unavailable", detail }`)
 * when PostgreSQL is unavailable; this function parses that payload cleanly so
 * callers receive the exact database health contract without losing detail.
 */
export async function getDatabaseHealth(
  signal?: AbortSignal,
): Promise<DatabaseHealthResponse> {
  const url = buildApiUrl("/health/db");

  let response: Response;
  try {
    response = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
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

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (
    typeof payload === "object" &&
    payload !== null &&
    "status" in payload &&
    "database" in payload
  ) {
    const candidate = payload as Record<string, unknown>;
    if (
      response.ok &&
      candidate.status === "ok" &&
      candidate.database === "connected"
    ) {
      return {
        status: "ok",
        database: "connected",
        detail:
          typeof candidate.detail === "string" ? candidate.detail : undefined,
      };
    }
    if (
      candidate.status === "error" &&
      candidate.database === "unavailable"
    ) {
      return {
        status: "error",
        database: "unavailable",
        detail:
          typeof candidate.detail === "string" ? candidate.detail : undefined,
      };
    }
  }

  if (!response.ok) {
    throw new ApiError({
      status: response.status,
      errorCode: response.status >= 500 ? "server_error" : "http_error",
      detail: "Database health check failed.",
    });
  }

  throw new ApiError({
    status: response.status,
    errorCode: "invalid_response",
    detail: "Received an unexpected database health response.",
  });
}

export async function getSystemHealth(
  signal?: AbortSignal,
): Promise<SystemHealthSnapshot> {
  const [apiResult, dbResult] = await Promise.allSettled([
    getHealth(signal),
    getDatabaseHealth(signal),
  ]);

  if (apiResult.status === "rejected" && isAbortError(apiResult.reason)) {
    throw apiResult.reason;
  }
  if (dbResult.status === "rejected" && isAbortError(dbResult.reason)) {
    throw dbResult.reason;
  }

  return {
    api: apiResult.status === "fulfilled" ? apiResult.value : null,
    apiError:
      apiResult.status === "rejected"
        ? apiResult.reason instanceof ApiError
          ? apiResult.reason.detail
          : "Backend API is unreachable."
        : null,
    database: dbResult.status === "fulfilled" ? dbResult.value : null,
    databaseError:
      dbResult.status === "rejected"
        ? dbResult.reason instanceof ApiError
          ? dbResult.reason.detail
          : "Database health check failed."
        : dbResult.value.database === "unavailable"
          ? (dbResult.value.detail ?? "PostgreSQL database is unavailable.")
          : null,
  };
}
