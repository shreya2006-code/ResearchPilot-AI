import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../client";
import {
  deleteDocument,
  getDocument,
  indexDocument,
  listDocuments,
  uploadDocument,
} from "../documents";
import { askQuestion } from "../qa";
import { searchDocuments } from "../retrieval";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("domain API wrappers", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("uploads PDF via multipart FormData without manual Content-Type and supports auto_index", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse(
        {
          id: "doc-123",
          original_filename: "paper.pdf",
          status: "completed",
          page_count: 4,
          file_size_bytes: 1024,
          content_type: "application/pdf",
          sha256_hash: "a".repeat(64),
          created_at: "2027-01-01T00:00:00Z",
          is_indexed: true,
          indexing_status: "indexed",
          chunk_count: 6,
          total_tokens: 1800,
          embedding_model: "BAAI/bge-small-en-v1.5",
          indexing_error: null,
        },
        201,
      ),
    );

    const file = new File(["%PDF-1.4"], "paper.pdf", {
      type: "application/pdf",
    });
    const res = await uploadDocument(file, { autoIndex: true });

    expect(res.indexing_status).toBe("indexed");
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("/api/v1/documents/upload?auto_index=true");
    expect(init?.body).toBeInstanceOf(FormData);
    expect((init?.headers as Headers).get("Content-Type")).toBeNull();
  });

  it("calls list, detail, index, and delete document endpoints with exact paths", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({ items: [], total: 0, limit: 10, offset: 5 }),
      )
      .mockResolvedValueOnce(jsonResponse({ id: "doc-1" }))
      .mockResolvedValueOnce(
        jsonResponse({
          document_id: "doc-1",
          status: "indexed",
          chunk_count: 3,
          total_tokens: 500,
          embedding_model: "BAAI/bge-small-en-v1.5",
          embedding_dimension: 384,
          reindexed: true,
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          document_id: "doc-1",
          original_filename: "paper.pdf",
          status: "deleted",
        }),
      );

    await listDocuments({ limit: 10, offset: 5 });
    await getDocument("doc-1");
    await indexDocument("doc-1", { forceReindex: true });
    await deleteDocument("doc-1");

    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      "/api/v1/documents?limit=10&offset=5",
    );
    expect(fetchMock.mock.calls[1]?.[0]).toBe("/api/v1/documents/doc-1");
    expect(fetchMock.mock.calls[2]?.[0]).toBe(
      "/api/v1/documents/doc-1/index?force_reindex=true",
    );
    expect(fetchMock.mock.calls[3]?.[0]).toBe("/api/v1/documents/doc-1");
    expect(fetchMock.mock.calls[3]?.[1]?.method).toBe("DELETE");
  });

  it("omits empty document_ids and strips unexpected keys in retrieval and QA requests", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          query: "diffusion models",
          mode: "hybrid",
          top_k: 5,
          total_results: 0,
          reranked: false,
          rerank_model: null,
          results: [],
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          question: "What dataset was used?",
          status: "insufficient_evidence",
          answer: "Insufficient evidence.",
          citations: [],
          retrieval_mode: "hybrid",
          reranked: false,
          rerank_model: null,
          context_chunk_count: 0,
          context_token_count: 0,
          llm_provider: null,
          llm_model: null,
          usage: null,
          retrieved_chunks: [],
        }),
      );

    await searchDocuments({
      query: "  diffusion models  ",
      document_ids: [],
      mode: "hybrid",
      top_k: 5,
      // Simulate accidental extra property at runtime
      ...({ extra_field: "must_not_be_sent" } as Record<string, unknown>),
    });

    await askQuestion({
      question: "  What dataset was used? ",
      document_ids: [],
      include_retrieved_chunks: true,
    });

    const retrievalBody = JSON.parse(
      String(fetchMock.mock.calls[0]?.[1]?.body),
    ) as Record<string, unknown>;
    expect(retrievalBody).toEqual({
      query: "diffusion models",
      mode: "hybrid",
      top_k: 5,
    });
    expect("document_ids" in retrievalBody).toBe(false);
    expect("extra_field" in retrievalBody).toBe(false);

    const qaBody = JSON.parse(
      String(fetchMock.mock.calls[1]?.[1]?.body),
    ) as Record<string, unknown>;
    expect(qaBody).toEqual({
      question: "What dataset was used?",
      include_retrieved_chunks: true,
    });
    expect("document_ids" in qaBody).toBe(false);
  });

  it("enforces reranker top_k limit client-side before sending", () => {
    expect(() =>
      searchDocuments({
        query: "attention",
        top_k: 25,
        rerank: true,
      }),
    ).toThrow(ApiError);

    expect(() =>
      askQuestion({
        question: "Compare methods",
        top_k: 25,
        rerank: true,
      }),
    ).toThrow(ApiError);
  });

  it("rejects blank document IDs in both retrieval and QA clients without calling fetch", () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");

    expect(() =>
      searchDocuments({
        query: "attention",
        document_ids: ["   "],
      }),
    ).toThrow(ApiError);

    expect(() =>
      searchDocuments({
        query: "attention",
        document_ids: ["11111111-1111-1111-1111-111111111111", ""],
      }),
    ).toThrow(ApiError);

    expect(() =>
      askQuestion({
        question: "Summarize the findings",
        document_ids: ["   "],
      }),
    ).toThrow(ApiError);

    expect(() =>
      askQuestion({
        question: "Summarize the findings",
        document_ids: ["11111111-1111-1111-1111-111111111111", "   "],
      }),
    ).toThrow(ApiError);

    expect(fetchMock).not.toHaveBeenCalled();
  });
});
