import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  buildApiUrl,
  isAbortError,
  normalizeDocumentIds,
  requestJson,
} from "../client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("API client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("executes a JSON GET request using relative paths and query parameters", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ items: [], total: 0, limit: 20, offset: 0 }),
      );

    const result = await requestJson<{
      items: unknown[];
      total: number;
      limit: number;
      offset: number;
    }>("/api/v1/documents", {
      query: { limit: 20, offset: 0, unused: undefined },
    });

    expect(result.total).toBe(0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("/api/v1/documents?limit=20&offset=0");
    expect(init?.method).toBe("GET");
    const headers = init?.headers as Headers;
    expect(headers.get("Accept")).toBe("application/json");
    expect(headers.get("Content-Type")).toBeNull();
  });

  it("sends JSON payloads with Content-Type application/json", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ ok: true }));

    await requestJson<{ ok: boolean }>("/api/v1/retrieval/search", {
      method: "POST",
      body: { query: "transformer attention" },
    });

    const [, init] = fetchMock.mock.calls[0]!;
    const headers = init?.headers as Headers;
    expect(headers.get("Content-Type")).toBe("application/json");
    expect(init?.body).toBe(JSON.stringify({ query: "transformer attention" }));
  });

  it("never sets Content-Type manually when sending FormData", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ id: "doc-1" }, 201));

    const formData = new FormData();
    formData.append(
      "file",
      new File(["%PDF-1.4 sample"], "paper.pdf", { type: "application/pdf" }),
    );

    await requestJson("/api/v1/documents/upload", {
      method: "POST",
      body: formData,
      headers: { "Content-Type": "multipart/form-data" },
    });

    const [, init] = fetchMock.mock.calls[0]!;
    const headers = init?.headers as Headers;
    expect(headers.get("Content-Type")).toBeNull();
    expect(init?.body).toBe(formData);
  });

  it("parses structured backend APIErrorResponse payloads", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse(
        {
          detail: "A document with identical content already exists.",
          error_code: "duplicate_document",
          document_id: "11111111-1111-1111-1111-111111111111",
        },
        409,
      ),
    );

    let caught: unknown;
    try {
      await requestJson("/api/v1/documents/upload", { method: "POST" });
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(ApiError);
    const apiErr = caught as ApiError;
    expect(apiErr.status).toBe(409);
    expect(apiErr.errorCode).toBe("duplicate_document");
    expect(apiErr.detail).toBe(
      "A document with identical content already exists.",
    );
    expect(apiErr.documentId).toBe("11111111-1111-1111-1111-111111111111");
  });

  it("parses FastAPI 422 validation error responses", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse(
        {
          detail: [
            {
              loc: ["body", "top_k"],
              msg: "Input should be greater than or equal to 1",
              type: "greater_than_equal",
            },
            {
              loc: ["body", "query"],
              msg: "Value error, Search query must not be blank.",
              type: "value_error",
            },
          ],
        },
        422,
      ),
    );

    let caught: unknown;
    try {
      await requestJson("/api/v1/retrieval/search", { method: "POST" });
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(ApiError);
    const apiErr = caught as ApiError;
    expect(apiErr.status).toBe(422);
    expect(apiErr.errorCode).toBe("validation_error");
    expect(apiErr.validationErrors).toHaveLength(2);
    expect(apiErr.detail).toContain("top_k");
    expect(apiErr.detail).toContain("query");
  });

  it("sanitizes unstructured 5xx server error bodies", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response("<html>Traceback: internal db_password leak</html>", {
        status: 500,
        headers: { "Content-Type": "text/html" },
      }),
    );

    let caught: unknown;
    try {
      await requestJson("/api/v1/documents");
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(ApiError);
    const apiErr = caught as ApiError;
    expect(apiErr.status).toBe(500);
    expect(apiErr.errorCode).toBe("server_error");
    expect(apiErr.detail).not.toContain("Traceback");
    expect(apiErr.detail).not.toContain("db_password");
  });

  it("propagates AbortSignal and rethrows AbortError without wrapping", async () => {
    const controller = new AbortController();
    const abortError = new DOMException("Request aborted", "AbortError");
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(abortError);

    controller.abort();

    let caught: unknown;
    try {
      await requestJson("/health", { signal: controller.signal });
    } catch (error) {
      caught = error;
    }

    expect(fetchMock).toHaveBeenCalledWith(
      "/health",
      expect.objectContaining({ signal: controller.signal }),
    );
    expect(isAbortError(caught)).toBe(true);
    expect(caught).not.toBeInstanceOf(ApiError);
  });

  it("accepts valid relative and http(s) API base URLs", () => {
    expect(buildApiUrl("/health", undefined, "")).toBe("/health");
    expect(buildApiUrl("/health", undefined, "/backend-proxy/")).toBe(
      "/backend-proxy/health",
    );
    expect(buildApiUrl("/health", undefined, "http://127.0.0.1:8000/")).toBe(
      "http://127.0.0.1:8000/health",
    );
    expect(
      buildApiUrl("/api/v1/documents", undefined, "https://api.example.org/v2/"),
    ).toBe("https://api.example.org/v2/api/v1/documents");
  });

  it("rejects unsafe API base URL schemes, backslash/protocol-relative paths, queries, fragments, credentials, and malformed URLs", () => {
    const unsafeBaseUrls = [
      "javascript:alert(1)",
      "data:text/html,<h1>x</h1>",
      "ftp://files.example.org",
      "file:///etc/passwd",
      "//evil.example.org",
      "/\\evil.example.org",
      "/proxy\\escape",
      "/proxy?token=1",
      "/proxy#section",
      "https://api.example.org?token=1",
      "https://api.example.org?",
      "https://api.example.org#frag",
      "https://api.example.org#",
      "https://user:pass@api.example.org",
      "https://user@api.example.org",
      "not a valid url",
    ];

    for (const badBase of unsafeBaseUrls) {
      let caught: unknown;
      try {
        buildApiUrl("/health", undefined, badBase);
      } catch (error) {
        caught = error;
      }
      expect(caught).toBeInstanceOf(ApiError);
      expect((caught as ApiError).errorCode).toBe("invalid_configuration");
    }
  });

  it("normalizes valid document IDs and rejects blank entries instead of widening scope", () => {
    expect(normalizeDocumentIds([])).toBeUndefined();
    expect(normalizeDocumentIds(null)).toBeUndefined();
    expect(normalizeDocumentIds(undefined)).toBeUndefined();
    expect(normalizeDocumentIds([" id-1 ", "id-1", "id-2"])).toEqual([
      "id-1",
      "id-2",
    ]);

    expect(() => normalizeDocumentIds([""])).toThrow(ApiError);
    expect(() => normalizeDocumentIds(["   "])).toThrow(ApiError);
    expect(() => normalizeDocumentIds(["id-1", "  "])).toThrow(ApiError);
  });
});
