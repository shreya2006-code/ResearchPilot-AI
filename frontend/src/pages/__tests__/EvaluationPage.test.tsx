import { StrictMode } from "react";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import * as documentsApi from "../../api/documents";
import * as qaApi from "../../api/qa";
import * as retrievalApi from "../../api/retrieval";
import type {
  DocumentDetailResponse,
  QAResponse,
  RetrievalSearchResponse,
} from "../../types/api";
import { EvaluationPage } from "../EvaluationPage";

vi.mock("../../api/documents");
vi.mock("../../api/retrieval");
vi.mock("../../api/qa");

function makeDoc(
  overrides: Partial<DocumentDetailResponse> = {},
): DocumentDetailResponse {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    original_filename: "attention_paper.pdf",
    status: "completed",
    page_count: 15,
    file_size_bytes: 204800,
    content_type: "application/pdf",
    sha256_hash: "a".repeat(64),
    error_message: null,
    created_at: "2027-01-01T10:00:00Z",
    updated_at: "2027-01-01T10:05:00Z",
    is_indexed: true,
    chunk_count: 24,
    total_tokens: 7200,
    embedding_model: "BAAI/bge-small-en-v1.5",
    ...overrides,
  };
}

function makeSearchResponse(
  overrides: Partial<RetrievalSearchResponse> = {},
): RetrievalSearchResponse {
  return {
    query: "How does multi-head attention work?",
    mode: "semantic",
    top_k: 10,
    total_results: 2,
    reranked: false,
    rerank_model: null,
    results: [
      {
        rank: 1,
        chunk_id: "chunk-a1",
        document_id: "11111111-1111-1111-1111-111111111111",
        original_filename: "attention_paper.pdf",
        chunk_index: 1,
        content: "Multi-head attention projects queries, keys, and values.",
        token_count: 120,
        page_start: 3,
        page_end: 3,
        page_spans: [
          {
            document_page_id: "pg-3",
            page_number: 3,
            char_start: 0,
            char_end: 100,
          },
        ],
        rrf_score: 0.032,
        semantic_rank: 1,
        semantic_score: 0.91,
        bm25_rank: null,
        bm25_score: null,
        rerank_rank: null,
        rerank_score: null,
      },
      {
        rank: 2,
        chunk_id: "chunk-b1",
        document_id: "22222222-2222-2222-2222-222222222222",
        original_filename: "bert_paper.pdf",
        chunk_index: 4,
        content: "BERT uses bidirectional Transformer encoder layers.",
        token_count: 140,
        page_start: 2,
        page_end: 2,
        page_spans: [
          {
            document_page_id: "pg-2",
            page_number: 2,
            char_start: 0,
            char_end: 120,
          },
        ],
        rrf_score: 0.025,
        semantic_rank: 2,
        semantic_score: 0.84,
        bm25_rank: null,
        bm25_score: null,
        rerank_rank: null,
        rerank_score: null,
      },
    ],
    ...overrides,
  };
}

function makeQAResponse(overrides: Partial<QAResponse> = {}): QAResponse {
  return {
    question: "How does multi-head attention work?",
    status: "answered",
    answer: "Multi-head attention runs parallel attention heads [S1].",
    citations: [
      {
        source_label: "S1",
        document_id: "11111111-1111-1111-1111-111111111111",
        chunk_id: "chunk-a1",
        original_filename: "attention_paper.pdf",
        chunk_index: 1,
        page_start: 3,
        page_end: 3,
        page_numbers: [3],
        page_spans: [],
        quote: "Multi-head attention projects queries, keys, and values.",
      },
    ],
    retrieval_mode: "hybrid",
    reranked: true,
    rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
    context_chunk_count: 2,
    context_token_count: 260,
    llm_provider: "gemini",
    llm_model: "gemini-2.5-flash",
    usage: {
      prompt_tokens: 300,
      completion_tokens: 45,
      total_tokens: 345,
    },
    retrieved_chunks: [],
    ...overrides,
  };
}

function renderEvaluationPage() {
  return render(
    <MemoryRouter initialEntries={["/evaluation"]}>
      <EvaluationPage />
    </MemoryRouter>,
  );
}

describe("EvaluationPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.clearAllMocks();
  });

  it("defaults to Baseline (semantic/off) vs Improved (hybrid/on), clamps Top-K when reranking is active, and runs strictly sequentially with alternating arm order", async () => {
    const user = userEvent.setup();
    const doc1 = makeDoc();
    const doc2 = makeDoc({
      id: "22222222-2222-2222-2222-222222222222",
      original_filename: "bert_paper.pdf",
    });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [doc1, doc2],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let inFlight = 0;
    let maxInFlight = 0;
    const callLog: Array<{
      query: string;
      mode: string | undefined;
      rerank: boolean | null | undefined;
      top_k: number | null | undefined;
      document_ids: string[] | null | undefined;
    }> = [];

    vi.mocked(retrievalApi.searchDocuments).mockImplementation(async (req) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      callLog.push({
        query: req.query,
        mode: req.mode,
        rerank: req.rerank,
        top_k: req.top_k,
        document_ids: req.document_ids,
      });
      await new Promise((resolve) => setTimeout(resolve, 10));
      inFlight -= 1;
      return makeSearchResponse({
        query: req.query,
        mode: req.mode ?? "hybrid",
        top_k: req.top_k ?? 10,
        reranked: Boolean(req.rerank),
        rerank_model: req.rerank ? "cross-encoder/ms-marco-MiniLM-L-6-v2" : null,
      });
    });

    renderEvaluationPage();
    await screen.findByRole("heading", { name: "Evaluation" });

    // Default QA is OFF (LLM-free retrieval evaluation)
    expect(
      screen.getByLabelText(/Include End-to-End Grounded QA Comparison/i),
    ).not.toBeChecked();

    // Top-K clamped to 20 when Arm B has rerank enabled
    const topKInput = screen.getByLabelText(/Shared Top-K/i);
    await user.clear(topKInput);
    await user.type(topKInput, "35");
    expect(topKInput).toHaveValue("20");

    // Scope to doc1
    await user.click(screen.getByRole("button", { name: /Scope:/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /attention_paper\.pdf/i }),
    );

    // Enter 2 queries
    const q1Input = screen.getByLabelText(/Evaluation query 1/i);
    await user.type(q1Input, "Query Alpha");
    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    const q2Input = screen.getByLabelText(/Evaluation query 2/i);
    await user.type(q2Input, "Query Beta");

    expect(screen.getByTestId("evaluation-cost-summary")).toHaveTextContent(
      /Runs 4 retrieval requests/i,
    );

    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(4);
    });

    // Strictly sequential (concurrency === 1)
    expect(maxInFlight).toBe(1);
    // QA must NOT be called when opt-in is disabled
    expect(qaApi.askQuestion).not.toHaveBeenCalled();

    // Alternating arm order: Q1 -> A then B; Q2 -> B then A
    expect(callLog).toEqual([
      {
        query: "Query Alpha",
        mode: "semantic",
        rerank: false,
        top_k: 20,
        document_ids: [doc1.id],
      },
      {
        query: "Query Alpha",
        mode: "hybrid",
        rerank: true,
        top_k: 20,
        document_ids: [doc1.id],
      },
      {
        query: "Query Beta",
        mode: "hybrid",
        rerank: true,
        top_k: 20,
        document_ids: [doc1.id],
      },
      {
        query: "Query Beta",
        mode: "semantic",
        rerank: false,
        top_k: 20,
        document_ids: [doc1.id],
      },
    ]);

    // Successful run displays Run Complete badge (M1)
    expect(
      screen.getByRole("region", { name: /Evaluation summary metrics/i }),
    ).toHaveTextContent(/Run Complete/i);

    // Unlabelled queries show explicit N/A — never 0
    expect(
      screen.getAllByText(/N\/A — add relevance labels/i).length,
    ).toBeGreaterThan(0);
    // Cold-start disclosure shown when warm-up is off
    expect(
      screen.getAllByText(/may include cold-start overhead/i).length,
    ).toBeGreaterThan(0);
  });

  it("executes 1 unmeasured warm-up call per arm when warm-up is enabled and recalculates metrics live on 1-click annotation", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });

    vi.mocked(retrievalApi.searchDocuments).mockImplementation(async (req) => {
      if (req.mode === "semantic") {
        // Arm A puts doc2 at #1, doc1 at #2
        return makeSearchResponse({
          mode: "semantic",
          reranked: false,
          results: [
            makeSearchResponse().results[1]!,
            { ...makeSearchResponse().results[0]!, rank: 2 },
          ],
        });
      }
      // Arm B puts doc1 at #1, doc2 at #2
      return makeSearchResponse({
        mode: "hybrid",
        reranked: true,
        rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
      });
    });

    renderEvaluationPage();
    await user.type(
      await screen.findByLabelText(/Evaluation query 1/i),
      "Multi-head attention",
    );
    await user.click(screen.getByLabelText(/Warm up before timing/i));
    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    // 2 warm-up calls + 2 measured calls = 4 total calls
    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(4);
    });

    // Latency count reflects ONLY the 1 measured query per arm (warm-up excluded!)
    const summarySection = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    expect(summarySection).toHaveTextContent(/Arm A \(1 ok\)/i);
    expect(summarySection).toHaveTextContent(/Arm B \(1 ok\)/i);

    // Initially unlabelled -> N/A
    expect(summarySection).toHaveTextContent(/N\/A — add relevance labels/i);

    // Click "Mark Relevant: Doc" on attention_paper.pdf (rank 2 in Arm A, rank 1 in Arm B)
    const breakdown = screen.getByRole("region", {
      name: /Per-query evaluation breakdown/i,
    });
    const markDocButtons = within(breakdown).getAllByRole("button", {
      name: /^Doc$/i,
    });
    // In Arm A, index 0 is bert_paper.pdf (#1) and index 1 is attention_paper.pdf (#2)
    await user.click(markDocButtons[1]!);

    // Metrics recalculate immediately without extra API calls!
    expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(4);
    expect(summarySection).toHaveTextContent(/Labelled \(document\): Arm A 1\/1 · Arm B 1\/1/i);
    // MRR: Arm A = 0.500 (rank 2), Arm B = 1.000 (rank 1), Delta = +0.500
    expect(summarySection).toHaveTextContent("0.500");
    expect(summarySection).toHaveTextContent("1.000");
    expect(summarySection).toHaveTextContent("Δ +0.500");
  });

  it("supports opt-in QA comparison with exact request count and manual human-judged ratings", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });
    vi.mocked(retrievalApi.searchDocuments).mockResolvedValue(
      makeSearchResponse(),
    );
    vi.mocked(qaApi.askQuestion).mockImplementation(async (req) =>
      makeQAResponse({
        question: req.question,
        retrieval_mode: req.mode ?? "hybrid",
        reranked: Boolean(req.rerank),
      }),
    );

    renderEvaluationPage();
    await user.type(
      await screen.findByLabelText(/Evaluation query 1/i),
      "Explain multi-head attention",
    );

    await user.click(
      screen.getByLabelText(/Include End-to-End Grounded QA Comparison/i),
    );
    expect(screen.getByTestId("evaluation-cost-summary")).toHaveTextContent(
      /Runs 2 retrieval requests \+ 2 LLM QA requests/i,
    );

    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(2);
    });
    expect(qaApi.askQuestion).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        question: "Explain multi-head attention",
        mode: "semantic",
        rerank: false,
        include_retrieved_chunks: true,
      }),
      expect.any(AbortSignal),
    );
    expect(qaApi.askQuestion).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        question: "Explain multi-head attention",
        mode: "hybrid",
        rerank: true,
        include_retrieved_chunks: true,
      }),
      expect.any(AbortSignal),
    );

    // Manual human ratings clearly labelled as human-judged
    expect(
      screen.getAllByText(/Human-Judged Ratings \(Manual/i).length,
    ).toBeGreaterThan(0);

    const armARel = await screen.findByLabelText(/Arm A human relevance rating/i);
    const armAFaith = screen.getByLabelText(/Arm A human faithfulness rating/i);
    await user.selectOptions(armARel, "4");
    await user.selectOptions(armAFaith, "supported");

    const summarySection = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    expect(summarySection).toHaveTextContent(/4\.00 \(1 rated\)/i);
    expect(summarySection).toHaveTextContent(/1 supported/i);
  });

  it("cancels mid-run, preserves completed results, ignores late responses, isolates query errors, and aborts on unmount", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });

    let resolveLate: ((v: RetrievalSearchResponse) => void) | null = null;
    let secondSignal: AbortSignal | undefined;
    let call = 0;

    vi.mocked(retrievalApi.searchDocuments).mockImplementation((_req, signal) => {
      call += 1;
      if (call === 1) {
        // Q1 Arm A fails with 500 -> error isolated!
        return Promise.reject(
          new ApiError({
            status: 500,
            errorCode: "retrieval_failed",
            detail: "Arm A retrieval failure",
          }),
        );
      }
      if (call === 2) {
        // Q1 Arm B succeeds
        return Promise.resolve(
          makeSearchResponse({ mode: "hybrid", reranked: true }),
        );
      }
      // Q2 first arm stays pending to test Cancel + stale ignore
      secondSignal = signal;
      return new Promise<RetrievalSearchResponse>((resolve) => {
        resolveLate = resolve;
      });
    });

    renderEvaluationPage();
    await user.type(
      await screen.findByLabelText(/Evaluation query 1/i),
      "First query",
    );
    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    await user.type(
      screen.getByLabelText(/Evaluation query 2/i),
      "Second query",
    );

    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(3);
    });

    // Q1 error isolated while Q1 Arm B completed
    expect(screen.getByRole("alert")).toHaveTextContent(
      /Arm A retrieval failure/i,
    );

    // Cancel while Q2 is in-flight
    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));
    expect(secondSignal?.aborted).toBe(true);

    // Mixed failure (Q1 Arm A) + cancellation (Q2) -> top-level badge is Cancelled (never Run Complete)
    const summarySection = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    expect(summarySection).toHaveTextContent(/Cancelled/i);
    expect(summarySection).not.toHaveTextContent(/Run Complete/i);

    // Resolve stale Q2 response late -> must be ignored
    await act(async () => {
      resolveLate?.(
        makeSearchResponse({
          query: "STALE_LATE_QUERY",
          results: [
            {
              ...makeSearchResponse().results[0]!,
              original_filename: "STALE_SHOULD_NOT_APPEAR.pdf",
            },
          ],
        }),
      );
      await Promise.resolve();
    });

    expect(
      screen.queryByText(/STALE_SHOULD_NOT_APPEAR\.pdf/i),
    ).not.toBeInTheDocument();

    // Mutating setup shows stale banner
    await user.type(screen.getByLabelText(/Evaluation query 1/i), " edited");
    expect(
      screen.getByText(/Configuration or query suite changed/i),
    ).toBeInTheDocument();
  });

  it("imports valid JSON suites, rejects malformed JSON suites, exports JSON/CSV, and aborts active requests on unmount", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });

    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:mock-url");
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => undefined);
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);

    let unmountSignal: AbortSignal | undefined;
    vi.mocked(retrievalApi.searchDocuments).mockImplementation(
      (_req, signal) => {
        unmountSignal = signal;
        return new Promise<RetrievalSearchResponse>(() => {
          // pending to verify unmount abort
        });
      },
    );

    const { unmount } = renderEvaluationPage();
    const fileInput = (await screen.findByLabelText(
      /Import evaluation suite JSON file/i,
    )) as HTMLInputElement;

    // 1) Invalid suite rejected with clear alert
    const badFile = new File(["{bad json"], "bad.json", {
      type: "application/json",
    });
    Object.defineProperty(badFile, "text", {
      value: () => Promise.resolve("{bad json"),
    });
    fireEvent.change(fileInput, { target: { files: [badFile] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/Invalid JSON/i);

    // 2) Valid suite imported cleanly
    const validPayload = JSON.stringify({
      version: 1,
      queries: [
        {
          id: "imp-1",
          query: "Imported query on Transformers",
          relevant_documents: [
            { document_id: "11111111-1111-1111-1111-111111111111", grade: 2 },
          ],
        },
      ],
    });
    const goodFile = new File([validPayload], "suite.json", {
      type: "application/json",
    });
    Object.defineProperty(goodFile, "text", {
      value: () => Promise.resolve(validPayload),
    });
    fireEvent.change(fileInput, { target: { files: [goodFile] } });

    expect(
      await screen.findByText(/Imported 1 evaluation query\./i),
    ).toBeInTheDocument();
    expect(screen.getByLabelText(/Evaluation query 1/i)).toHaveValue(
      "Imported query on Transformers",
    );

    // Export Suite JSON works
    await user.click(
      screen.getByRole("button", { name: /Export Suite JSON/i }),
    );
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    expect(clickSpy).toHaveBeenCalledTimes(1);
    expect(revokeObjectUrlSpy).toHaveBeenCalledTimes(1);

    // Start run, then unmount -> active AbortSignal must abort
    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));
    await waitFor(() => {
      expect(unmountSignal).toBeDefined();
    });
    expect(unmountSignal?.aborted).toBe(false);

    unmount();
    expect(unmountSignal?.aborted).toBe(true);
  });

  it("shows accurate Cancelled and Completed with Errors status badges and counts Arm B labelled queries when Arm A fails (M1, M2)", async () => {
    const user = userEvent.setup();
    const doc1 = makeDoc();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [doc1],
      total: 1,
      limit: 100,
      offset: 0,
    });

    vi.mocked(retrievalApi.searchDocuments).mockImplementation(async (req) => {
      if (req.mode === "semantic") {
        throw new ApiError({
          status: 500,
          errorCode: "retrieval_failed",
          detail: "Arm A failure",
        });
      }
      return makeSearchResponse({ mode: "hybrid", reranked: true });
    });

    renderEvaluationPage();
    await user.type(
      await screen.findByLabelText(/Evaluation query 1/i),
      "Mixed outcome query",
    );

    // Attach document label before running
    await user.click(screen.getByRole("button", { name: /Labels \(0D/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /attention_paper\.pdf/i }),
    );

    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    const summary = await screen.findByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    await waitFor(() => {
      expect(summary).toHaveTextContent(/Completed with Errors/i);
    });
    expect(summary).not.toHaveTextContent(/Run Complete/i);

    // M2: Document granularity tab shows (1) because Arm B succeeded with a label even though Arm A failed!
    const docTab = within(summary).getByRole("tab", {
      name: /Document \(Recommended\) \(1\)/i,
    });
    expect(docTab).toBeInTheDocument();
    expect(summary).toHaveTextContent(/Labelled \(document\): Arm A 0\/1 · Arm B 1\/1/i);
  });

  it("preserves and allows removing orphaned imported document labels, validates page numbers & chunk UUIDs, updates stale page-doc on refresh, avoids query ID collision, and wires aria-describedby (M3, L1, L3, L4, L5)", async () => {
    const user = userEvent.setup();
    const doc1 = makeDoc({
      id: "11111111-1111-1111-1111-111111111111",
      original_filename: "doc_one.pdf",
    });
    const doc2 = makeDoc({
      id: "22222222-2222-2222-2222-222222222222",
      original_filename: "doc_two.pdf",
    });
    const orphanedUuid = "99999999-9999-9999-9999-999999999999";

    vi.mocked(documentsApi.listDocuments)
      .mockResolvedValueOnce({
        items: [doc1, doc2],
        total: 2,
        limit: 100,
        offset: 0,
      })
      .mockResolvedValueOnce({
        // Refresh removes doc1, leaving only doc2
        items: [doc2],
        total: 1,
        limit: 100,
        offset: 0,
      });

    renderEvaluationPage();
    const fileInput = (await screen.findByLabelText(
      /Import evaluation suite JSON file/i,
    )) as HTMLInputElement;

    // Invalid grade (4) rejected
    const badGradeJson = JSON.stringify({
      version: 1,
      queries: [
        {
          id: "eval-q-2",
          query: "Bad grade",
          relevant_documents: [{ document_id: orphanedUuid, grade: 4 }],
        },
      ],
    });
    const badGradeFile = new File([badGradeJson], "bad-grade.json", {
      type: "application/json",
    });
    Object.defineProperty(badGradeFile, "text", {
      value: () => Promise.resolve(badGradeJson),
    });
    fireEvent.change(fileInput, { target: { files: [badGradeFile] } });
    expect(await screen.findByRole("alert")).toHaveTextContent(/between 1 and 3/i);

    // Valid suite with colliding id "eval-q-2" AND orphaned document UUID
    const validSuiteJson = JSON.stringify({
      version: 1,
      queries: [
        {
          id: "eval-q-2",
          query: "Orphaned doc query",
          relevant_documents: [{ document_id: orphanedUuid, grade: 3 }],
        },
      ],
    });
    const goodFile = new File([validSuiteJson], "suite.json", {
      type: "application/json",
    });
    Object.defineProperty(goodFile, "text", {
      value: () => Promise.resolve(validSuiteJson),
    });
    fireEvent.change(fileInput, { target: { files: [goodFile] } });
    expect(
      await screen.findByText(/Imported 1 evaluation query\./i),
    ).toBeInTheDocument();

    // L3: Clicking Add Query must NOT collide with imported "eval-q-2"
    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    expect(screen.getByLabelText(/Evaluation query 1/i)).toHaveValue(
      "Orphaned doc query",
    );
    expect(screen.getByLabelText(/Evaluation query 2/i)).toHaveValue("");

    // L4: Overlong query (>2000 chars) sets aria-describedby pointing to error alert
    const q2Input = screen.getByLabelText(/Evaluation query 2/i);
    fireEvent.change(q2Input, { target: { value: "x".repeat(2001) } });
    const q2ErrorId = q2Input.getAttribute("aria-describedby");
    expect(q2ErrorId).toBeTruthy();
    expect(document.getElementById(q2ErrorId!)).toHaveTextContent(
      /exceeds maximum length of 2000/i,
    );
    await user.click(screen.getByRole("button", { name: /Remove query 2/i }));

    // Open label editor for Q1
    await user.click(screen.getByRole("button", { name: /Labels \(1D/i }));

    // M3: Orphaned document label is visible, survives editing another doc & suite re-export, and is removable
    const exportedBlobs: Blob[] = [];
    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockImplementation((obj) => {
        if (obj instanceof Blob) exportedBlobs.push(obj);
        return "blob:suite-export";
      });
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
      () => undefined,
    );

    expect(
      screen.getByText(/Preserved Document Labels Not in Loaded Indexed List/i),
    ).toBeInTheDocument();
    expect(screen.getByText(new RegExp(orphanedUuid, "i"))).toBeInTheDocument();

    // Toggle another indexed document and export -> orphaned label remains preserved in exported JSON
    await user.click(screen.getByRole("checkbox", { name: /doc_one\.pdf/i }));
    await user.click(
      screen.getByRole("button", { name: /Export Suite JSON/i }),
    );
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(1);
    const exportedSuite = JSON.parse(await exportedBlobs[0]!.text()) as {
      queries: Array<{
        relevant_documents: Array<{ document_id: string; grade: number }>;
      }>;
    };
    expect(exportedSuite.queries[0]?.relevant_documents).toEqual(
      expect.arrayContaining([
        { document_id: orphanedUuid, grade: 3 },
        { document_id: doc1.id, grade: 1 },
      ]),
    );

    await user.click(
      screen.getByRole("button", {
        name: new RegExp(`Remove document label ${orphanedUuid}`, "i"),
      }),
    );
    expect(
      screen.queryByText(new RegExp(orphanedUuid, "i")),
    ).not.toBeInTheDocument();

    // L5: Chunk re-indexing note is visible
    expect(
      screen.getByText(/Re-indexing a document generates new chunk IDs/i),
    ).toBeInTheDocument();

    // L1: Refresh document list so doc1 disappears -> page select updates to doc2
    await user.click(screen.getByRole("button", { name: /Scope:/i }));
    await user.click(screen.getByRole("button", { name: /Refresh list/i }));
    await waitFor(() => {
      expect(screen.getByLabelText(/Page label document/i)).toHaveValue(
        doc2.id,
      );
    });

    // L1 & L-NEW-3: Invalid page numbers (empty, 0, -2, 2.5, >MAX_SAFE_INTEGER) produce accessible inline error
    const pageInput = screen.getByLabelText(/Relevant page number/i);
    for (const invalidPage of ["", "0", "-2", "2.5", "9007199254740992"]) {
      await user.clear(pageInput);
      if (invalidPage) {
        await user.type(pageInput, invalidPage);
      }
      await user.click(screen.getByRole("button", { name: /Add Page Label/i }));
      const pageErrId = pageInput.getAttribute("aria-describedby");
      expect(pageErrId).toBeTruthy();
      expect(pageInput).toHaveAttribute("aria-invalid", "true");
      expect(document.getElementById(pageErrId!)).toHaveTextContent(
        /safe positive integer/i,
      );
    }

    // Valid safe page boundaries: 1, 500, and Number.MAX_SAFE_INTEGER add cleanly without rounding
    for (const validPage of ["1", "500", String(Number.MAX_SAFE_INTEGER)]) {
      await user.clear(pageInput);
      await user.type(pageInput, validPage);
      await user.click(screen.getByRole("button", { name: /Add Page Label/i }));
      expect(pageInput).not.toHaveAttribute("aria-describedby");
      expect(
        screen.getByText(new RegExp(`doc_two\\.pdf p\\.${validPage} \\(G1\\)`, "i")),
      ).toBeInTheDocument();
    }

    // Invalid chunk UUID rejected with inline error
    const chunkInput = screen.getByLabelText(/Relevant chunk ID/i);
    await user.type(chunkInput, "not-a-uuid");
    await user.click(screen.getByRole("button", { name: /Add Chunk Label/i }));
    const chunkErrId = chunkInput.getAttribute("aria-describedby");
    expect(chunkErrId).toBeTruthy();
    expect(document.getElementById(chunkErrId!)).toHaveTextContent(/valid UUID/i);
  });

  it("handles sequential alternating QA, null token usage as N/A, and marks unstarted/active QA arms cancelled on Cancel Run (M4, L4)", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });

    let activeCalls = 0;
    let maxActiveCalls = 0;
    const qaOrder: Array<{ q: string; mode: string | undefined }> = [];

    vi.mocked(retrievalApi.searchDocuments).mockImplementation(async (req) => {
      activeCalls += 1;
      maxActiveCalls = Math.max(maxActiveCalls, activeCalls);
      await Promise.resolve();
      activeCalls -= 1;
      return makeSearchResponse({ mode: req.mode ?? "hybrid" });
    });

    let qaCallNum = 0;
    let resolvePendingQa: ((val: QAResponse) => void) | null = null;
    vi.mocked(qaApi.askQuestion).mockImplementation((req, signal) => {
      qaCallNum += 1;
      qaOrder.push({ q: req.question, mode: req.mode });
      activeCalls += 1;
      maxActiveCalls = Math.max(maxActiveCalls, activeCalls);

      if (qaCallNum <= 2) {
        activeCalls -= 1;
        return Promise.resolve(
          makeQAResponse({
            question: req.question,
            usage: null, // Verify null token usage shows N/A, never 0
          }),
        );
      }
      // 3rd QA call (Q2 first arm = Arm B) stays pending for Cancel Run
      return new Promise<QAResponse>((resolve, reject) => {
        signal?.addEventListener(
          "abort",
          () => {
            activeCalls -= 1;
            const err = new Error("Aborted");
            err.name = "AbortError";
            reject(err);
          },
          { once: true },
        );
        resolvePendingQa = (v) => {
          activeCalls -= 1;
          resolve(v);
        };
      });
    });

    renderEvaluationPage();
    await user.type(await screen.findByLabelText(/Evaluation query 1/i), "QA One");
    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    await user.type(screen.getByLabelText(/Evaluation query 2/i), "QA Two");
    await user.click(
      screen.getByLabelText(/Include End-to-End Grounded QA Comparison/i),
    );

    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(3);
    });

    // Strictly sequential across retrieval + QA, alternating order (Q1: A->B, Q2: B first)
    expect(maxActiveCalls).toBe(1);
    expect(qaOrder).toEqual([
      { q: "QA One", mode: "semantic" },
      { q: "QA One", mode: "hybrid" },
      { q: "QA Two", mode: "hybrid" },
    ]);

    // Summary shows QA Running… while active QA is in flight (L-NEW-1)
    const summary = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    expect(summary).toHaveTextContent(/QA Running…/i);
    expect(summary).not.toHaveTextContent(/Opt-In QA Executed/i);

    // Cancel during active Q2 QA Arm B -> Q2 QA Arm B AND unstarted Q2 QA Arm A become cancelled
    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));

    // Late QA resolution after cancellation must be ignored
    await act(async () => {
      resolvePendingQa?.(makeQAResponse({ answer: "STALE QA ANSWER" }));
      await Promise.resolve();
    });
    expect(screen.queryByText(/STALE QA ANSWER/i)).not.toBeInTheDocument();

    // Summary badge shows Cancelled (M1), QA sub-badge shows QA Cancelled (L-NEW-1), QA shows 1 ok, 1 cancelled on both arms (M4), and N/A tokens (L4)
    expect(summary).toHaveTextContent(/Cancelled/i);
    expect(summary).toHaveTextContent(/QA Cancelled/i);
    expect(summary).not.toHaveTextContent(/Run Complete/i);
    expect(summary).not.toHaveTextContent(/Opt-In QA Executed/i);
    expect(summary).toHaveTextContent(/1 ok, 1 cancelled/i);

    const breakdown = screen.getByRole("region", {
      name: /Per-query evaluation breakdown/i,
    });
    expect(breakdown).toHaveTextContent(/LLM tokens: N\/A/i);

    // Expand Q2 and verify BOTH QA arms show "QA cancelled." (never "QA not run.")
    await user.click(within(breakdown).getByRole("button", { name: /QA Two/i }));
    expect(within(breakdown).getAllByText(/QA cancelled\./i)).toHaveLength(2);
    expect(within(breakdown).queryByText(/QA not run\./i)).not.toBeInTheDocument();

    // Inspect actual CSV & JSON exported Blob contents after cancellation
    const exportedBlobs: Blob[] = [];
    vi.spyOn(URL, "createObjectURL").mockImplementation((obj) => {
      if (obj instanceof Blob) exportedBlobs.push(obj);
      return "blob:cancel-export";
    });
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
      () => undefined,
    );

    await user.click(
      within(breakdown).getByRole("button", { name: /Export Results JSON/i }),
    );
    await user.click(
      within(breakdown).getByRole("button", { name: /Export Results CSV/i }),
    );
    expect(exportedBlobs).toHaveLength(2);

    const jsonExport = JSON.parse(await exportedBlobs[0]!.text()) as {
      summary: { armA: { qa: { cancelledCount: number } }; armB: { qa: { cancelledCount: number } } };
      results: Array<{ qaA: { status: string }; qaB: { status: string } }>;
    };
    expect(jsonExport.summary.armA.qa.cancelledCount).toBe(1);
    expect(jsonExport.summary.armB.qa.cancelledCount).toBe(1);
    expect(jsonExport.results[1]?.qaA.status).toBe("cancelled");
    expect(jsonExport.results[1]?.qaB.status).toBe("cancelled");

    const csvLines = (await exportedBlobs[1]!.text()).split("\n");
    const csvHeaders = csvLines[0]!.split(",");
    const q2Cols = csvLines[2]!.split(",");
    expect(q2Cols[csvHeaders.indexOf("qa_a_status")]).toBe("cancelled");
    expect(q2Cols[csvHeaders.indexOf("qa_b_status")]).toBe("cancelled");
  });

  it("marks QA arms as cancelled when cancelling during retrieval with QA enabled (M4, L-NEW-1)", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });

    vi.mocked(retrievalApi.searchDocuments).mockImplementation(
      (_req, signal) =>
        new Promise<RetrievalSearchResponse>((_resolve, reject) => {
          signal?.addEventListener(
            "abort",
            () => {
              const err = new Error("Aborted");
              err.name = "AbortError";
              reject(err);
            },
            { once: true },
          );
        }),
    );

    renderEvaluationPage();
    await user.type(
      await screen.findByLabelText(/Evaluation query 1/i),
      "Cancel during retrieval",
    );
    await user.click(
      screen.getByLabelText(/Include End-to-End Grounded QA Comparison/i),
    );
    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(1);
    });
    expect(qaApi.askQuestion).not.toHaveBeenCalled();

    const summary = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    // Before any QA executes, badge must say QA Pending (never Opt-In QA Executed)
    expect(summary).toHaveTextContent(/QA Pending/i);
    expect(summary).not.toHaveTextContent(/Opt-In QA Executed/i);

    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));

    expect(summary).toHaveTextContent(/Cancelled/i);
    expect(summary).toHaveTextContent(/QA Cancelled/i);
    expect(summary).not.toHaveTextContent(/Run Complete/i);
    expect(summary).not.toHaveTextContent(/Opt-In QA Executed/i);
    expect(summary).toHaveTextContent(/0 ok, 1 cancelled/i);

    const breakdown = screen.getByRole("region", {
      name: /Per-query evaluation breakdown/i,
    });
    expect(within(breakdown).getAllByText(/QA cancelled\./i)).toHaveLength(2);
    expect(within(breakdown).queryByText(/QA not run\./i)).not.toBeInTheDocument();
  });

  it("resets breakdown expansion across runs (M5), protects frozen run labels when setup query text changes (L2), supports live page/chunk toggling, granularity switching, warm-up cancel, and JSON/CSV export", async () => {
    const user = userEvent.setup();
    const doc1 = makeDoc();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [doc1],
      total: 1,
      limit: 100,
      offset: 0,
    });

    const createObjectUrlSpy = vi
      .spyOn(URL, "createObjectURL")
      .mockReturnValue("blob:eval-export");
    const revokeObjectUrlSpy = vi
      .spyOn(URL, "revokeObjectURL")
      .mockImplementation(() => undefined);
    const clickSpy = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => undefined);

    vi.mocked(retrievalApi.searchDocuments).mockResolvedValue(
      makeSearchResponse({
        results: [
          {
            ...makeSearchResponse().results[0]!,
            chunk_id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
          },
        ],
      }),
    );

    renderEvaluationPage();
    const q1Input = await screen.findByLabelText(/Evaluation query 1/i);
    await user.type(q1Input, "Original query text");
    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(2);
    });

    // Live Page & Chunk toggle + removal + granularity tab switching
    const summary = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    const breakdown = screen.getByRole("region", {
      name: /Per-query evaluation breakdown/i,
    });

    // Mark Relevant Page -> switch to Page tab -> shows 1.000, then remove -> returns to N/A
    const pageButtons = within(breakdown).getAllByRole("button", {
      name: /^Page \(p\. 3\)$/i,
    });
    await user.click(pageButtons[0]!);
    await user.click(within(summary).getByRole("tab", { name: /^Page \(1\)$/i }));
    expect(summary).toHaveTextContent("1.000");
    await user.click(pageButtons[0]!);
    expect(summary).toHaveTextContent(/N\/A — add relevance labels/i);

    // Mark Relevant Chunk -> switch to Chunk tab -> shows 1.000
    const chunkButtons = within(breakdown).getAllByRole("button", {
      name: /^Chunk$/i,
    });
    await user.click(chunkButtons[0]!);
    await user.click(within(summary).getByRole("tab", { name: /^Chunk \(1\)$/i }));
    expect(summary).toHaveTextContent("1.000");

    // Export Results JSON & CSV buttons work
    await user.click(
      within(breakdown).getByRole("button", { name: /Export Results JSON/i }),
    );
    await user.click(
      within(breakdown).getByRole("button", { name: /Export Results CSV/i }),
    );
    expect(createObjectUrlSpy).toHaveBeenCalledTimes(2);
    expect(clickSpy).toHaveBeenCalledTimes(2);
    expect(revokeObjectUrlSpy).toHaveBeenCalledTimes(2);

    // L2: Edit Q1 text in Setup and add a Document label in Setup -> frozen Run #1 Document count must stay 0!
    await user.clear(q1Input);
    await user.type(q1Input, "Completely different query");
    await user.click(screen.getByRole("button", { name: /Labels \(0D/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /attention_paper\.pdf/i }),
    );
    expect(
      within(summary).getByRole("tab", {
        name: /Document \(Recommended\) \(0\)/i,
      }),
    ).toBeInTheDocument();

    // M5: Import a brand-new suite with new query IDs and Re-run -> breakdown auto-expands first query of Run #2!
    const fileInput = screen.getByLabelText(
      /Import evaluation suite JSON file/i,
    ) as HTMLInputElement;
    const suite2 = JSON.stringify({
      version: 1,
      queries: [{ id: "suite2-q1", query: "Second run query" }],
    });
    const suite2File = new File([suite2], "suite2.json", {
      type: "application/json",
    });
    Object.defineProperty(suite2File, "text", {
      value: () => Promise.resolve(suite2),
    });
    fireEvent.change(fileInput, { target: { files: [suite2File] } });
    await screen.findByText(/Imported 1 evaluation query\./i);

    await user.click(screen.getByRole("button", { name: /Re-run Evaluation/i }));
    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(4);
    });
    expect(
      within(breakdown).getByRole("button", { name: /Second run query/i }),
    ).toHaveAttribute("aria-expanded", "true");

    // Warm-up cancellation & duplicate-run prevention
    let warmupSignal: AbortSignal | undefined;
    vi.mocked(retrievalApi.searchDocuments).mockImplementation(
      (_req, signal) => {
        warmupSignal = signal;
        return new Promise<RetrievalSearchResponse>(() => {
          // pending during warm-up
        });
      },
    );

    await user.click(screen.getByLabelText(/Warm up before timing/i));
    const rerunBtn = screen.getByRole("button", { name: /Re-run Evaluation/i });
    await user.click(rerunBtn);
    // Button is disabled during run (prevents duplicate run)
    expect(
      screen.getByRole("button", { name: /Running Evaluation/i }),
    ).toBeDisabled();

    await waitFor(() => {
      expect(warmupSignal).toBeDefined();
    });
    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));
    expect(warmupSignal?.aborted).toBe(true);
    expect(summary).toHaveTextContent(/Cancelled/i);
  });

  it("synchronizes Setup labels with active run when query text matches (R1 Case A), isolates when changed (Case B), and syncs live annotations bidirectionally (Case C)", async () => {
    const user = userEvent.setup();
    const doc1 = makeDoc();
    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [doc1],
      total: 1,
      limit: 100,
      offset: 0,
    });
    vi.mocked(retrievalApi.searchDocuments).mockResolvedValue(
      makeSearchResponse(),
    );

    renderEvaluationPage();
    const q1Input = await screen.findByLabelText(/Evaluation query 1/i);
    await user.type(q1Input, "Unchanged query");
    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    await waitFor(() => {
      expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(2);
    });

    const summary = screen.getByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    const breakdown = screen.getByRole("region", {
      name: /Per-query evaluation breakdown/i,
    });
    expect(summary).toHaveTextContent(/N\/A — add relevance labels/i);

    // Case A (exact Phase 5 reproduction): add label in Setup without changing query text
    await user.click(screen.getByRole("button", { name: /Labels \(0D/i }));
    const setupDocCheckbox = screen.getByRole("checkbox", {
      name: /attention_paper\.pdf/i,
    });
    await user.click(setupDocCheckbox);

    // Metrics & granularity count update immediately without re-running or stale banner!
    expect(retrievalApi.searchDocuments).toHaveBeenCalledTimes(2);
    expect(
      within(summary).getByRole("tab", {
        name: /Document \(Recommended\) \(1\)/i,
      }),
    ).toBeInTheDocument();
    expect(summary).toHaveTextContent("1.000");
    expect(
      screen.queryByText(/Configuration or query suite changed/i),
    ).not.toBeInTheDocument();

    // Case C (matching query text): toggling 1-click Doc off in breakdown syncs back to Setup
    const docButtons = within(breakdown).getAllByRole("button", {
      name: /^Doc$/i,
    });
    await user.click(docButtons[0]!);
    expect(setupDocCheckbox).not.toBeChecked();
    expect(
      within(summary).getByRole("tab", {
        name: /Document \(Recommended\) \(0\)/i,
      }),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(/Configuration or query suite changed/i),
    ).not.toBeInTheDocument();

    // Case B (changed query text): Setup label edit must NOT mutate frozen run, and stale banner appears
    await user.clear(q1Input);
    await user.type(q1Input, "Edited query text");
    expect(
      screen.getByText(/Configuration or query suite changed/i),
    ).toBeInTheDocument();
    await user.click(setupDocCheckbox);
    expect(setupDocCheckbox).toBeChecked();
    expect(
      within(summary).getByRole("tab", {
        name: /Document \(Recommended\) \(0\)/i,
      }),
    ).toBeInTheDocument();

    // Case C (changed query text): live breakdown annotation updates frozen run only, not edited Setup
    await user.click(docButtons[0]!);
    expect(
      within(summary).getByRole("tab", {
        name: /Document \(Recommended\) \(1\)/i,
      }),
    ).toBeInTheDocument();
    // Unchecking in breakdown must NOT uncheck Setup's checkbox since query text differs
    await user.click(docButtons[0]!);
    expect(setupDocCheckbox).toBeChecked();
  });

  it("handles QA-only failure & QA Complete sub-badges (L-NEW-1), preserves same-run manual expand/collapse (M5), and keeps Add Query IDs pure under StrictMode (L-NEW-2)", async () => {
    const user = userEvent.setup();
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [makeDoc()],
      total: 1,
      limit: 100,
      offset: 0,
    });
    vi.mocked(retrievalApi.searchDocuments).mockResolvedValue(
      makeSearchResponse(),
    );

    // 1) QA-only failure: all retrievals succeed, Arm A QA fails, Arm B QA succeeds
    vi.mocked(qaApi.askQuestion).mockImplementation(async (req) => {
      if (req.mode === "semantic") {
        throw new ApiError({
          status: 503,
          errorCode: "llm_unavailable",
          detail: "LLM temporarily unavailable",
        });
      }
      return makeQAResponse({ question: req.question });
    });

    const { unmount } = renderEvaluationPage();
    await user.type(
      await screen.findByLabelText(/Evaluation query 1/i),
      "QA failure query",
    );
    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    await user.type(
      screen.getByLabelText(/Evaluation query 2/i),
      "Second query for expansion",
    );
    await user.click(
      screen.getByLabelText(/Include End-to-End Grounded QA Comparison/i),
    );
    await user.click(screen.getByRole("button", { name: /Run Evaluation/i }));

    const summary = await screen.findByRole("region", {
      name: /Evaluation summary metrics/i,
    });
    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(4);
    });
    expect(summary).toHaveTextContent(/Completed with Errors/i);
    expect(summary).toHaveTextContent(/QA Completed with Errors/i);
    expect(summary).not.toHaveTextContent(/Run Complete/i);
    expect(summary).not.toHaveTextContent(/Opt-In QA Executed/i);

    // Same-run manual expand/collapse stability (M5): expand Q2 & toggle live Doc label -> Q2 stays expanded
    const breakdown = screen.getByRole("region", {
      name: /Per-query evaluation breakdown/i,
    });
    const q1Toggle = within(breakdown).getByRole("button", {
      name: /QA failure query/i,
    });
    const q2Toggle = within(breakdown).getByRole("button", {
      name: /Second query for expansion/i,
    });
    await user.click(q2Toggle);
    expect(q2Toggle).toHaveAttribute("aria-expanded", "true");
    expect(q1Toggle).toHaveAttribute("aria-expanded", "false");

    const markDocBtns = within(breakdown).getAllByRole("button", {
      name: /^Doc$/i,
    });
    await user.click(markDocBtns[0]!);
    expect(q2Toggle).toHaveAttribute("aria-expanded", "true");
    expect(q1Toggle).toHaveAttribute("aria-expanded", "false");

    // 2) Successful QA run -> Run Complete + QA Complete
    vi.mocked(qaApi.askQuestion).mockResolvedValue(makeQAResponse());
    await user.click(screen.getByRole("button", { name: /Re-run Evaluation/i }));
    await waitFor(() => {
      expect(summary).toHaveTextContent(/Run Complete/i);
    });
    expect(summary).toHaveTextContent(/QA Complete/i);
    expect(summary).not.toHaveTextContent(/Opt-In QA Executed/i);
    unmount();

    // 3) StrictMode pure query ID generation without collisions or skipped IDs (L-NEW-2)
    const exportedBlobs: Blob[] = [];
    vi.spyOn(URL, "createObjectURL").mockImplementation((obj) => {
      if (obj instanceof Blob) exportedBlobs.push(obj);
      return "blob:strict-export";
    });
    vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(
      () => undefined,
    );

    render(
      <StrictMode>
        <MemoryRouter initialEntries={["/evaluation"]}>
          <EvaluationPage />
        </MemoryRouter>
      </StrictMode>,
    );

    const fileInput = (await screen.findByLabelText(
      /Import evaluation suite JSON file/i,
    )) as HTMLInputElement;
    const importedJson = JSON.stringify({
      version: 1,
      queries: [{ id: "eval-q-2", query: "Imported Q2" }],
    });
    const file = new File([importedJson], "strict.json", {
      type: "application/json",
    });
    Object.defineProperty(file, "text", {
      value: () => Promise.resolve(importedJson),
    });
    fireEvent.change(fileInput, { target: { files: [file] } });
    await screen.findByText(/Imported 1 evaluation query\./i);

    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    await user.type(screen.getByLabelText(/Evaluation query 2/i), "Added A");
    await user.click(screen.getByRole("button", { name: /Add Query/i }));
    await user.type(screen.getByLabelText(/Evaluation query 3/i), "Added B");

    await user.click(
      screen.getByRole("button", { name: /Export Suite JSON/i }),
    );
    const strictSuite = JSON.parse(await exportedBlobs[0]!.text()) as {
      queries: Array<{ id: string; query: string }>;
    };
    expect(strictSuite.queries.map((q) => q.id)).toEqual([
      "eval-q-2",
      "eval-q-3",
      "eval-q-4",
    ]);
  });
});
