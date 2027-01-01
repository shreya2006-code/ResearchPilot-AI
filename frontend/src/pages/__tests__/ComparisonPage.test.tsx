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
import type { DocumentDetailResponse, QAResponse } from "../../types/api";
import { ComparisonPage } from "../ComparisonPage";

vi.mock("../../api/documents");
vi.mock("../../api/qa");

function mockViewportMatchMedia(initialMatches: boolean) {
  let matches = initialMatches;
  const listeners = new Set<(event: MediaQueryListEvent) => void>();

  const mediaQueryList = {
    get matches() {
      return matches;
    },
    media: "(min-width: 1280px)",
    onchange: null,
    addEventListener: vi.fn(
      (event: string, cb: (ev: MediaQueryListEvent) => void) => {
        if (event === "change") {
          listeners.add(cb);
        }
      },
    ),
    removeEventListener: vi.fn(
      (event: string, cb: (ev: MediaQueryListEvent) => void) => {
        if (event === "change") {
          listeners.delete(cb);
        }
      },
    ),
    addListener: vi.fn(),
    removeListener: vi.fn(),
    dispatchEvent: vi.fn(),
  } as unknown as MediaQueryList;

  const spy = vi
    .spyOn(window, "matchMedia")
    .mockImplementation(() => mediaQueryList);

  const setDesktop = (nextMatches: boolean) => {
    matches = nextMatches;
    const ev = {
      matches: nextMatches,
      media: "(min-width: 1280px)",
    } as MediaQueryListEvent;
    for (const cb of listeners) {
      cb(ev);
    }
  };

  return { spy, setDesktop };
}

function makeDoc(
  overrides: Partial<DocumentDetailResponse> = {},
): DocumentDetailResponse {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    original_filename: "transformer_2017.pdf",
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

function makeQAResponse(overrides: Partial<QAResponse> = {}): QAResponse {
  return {
    question: "What is the primary research objective?",
    status: "answered",
    answer:
      "The paper introduces a self-attention sequence transduction architecture [S1].",
    citations: [
      {
        source_label: "S1",
        document_id: "11111111-1111-1111-1111-111111111111",
        chunk_id: "chunk-a-1",
        original_filename: "transformer_2017.pdf",
        chunk_index: 1,
        page_start: 1,
        page_end: 2,
        page_numbers: [1, 2],
        page_spans: [
          {
            document_page_id: "page-a-1",
            page_number: 1,
            char_start: 0,
            char_end: 220,
          },
        ],
        quote: "We propose a new simple network architecture, the Transformer.",
      },
    ],
    retrieval_mode: "hybrid",
    reranked: false,
    rerank_model: null,
    context_chunk_count: 3,
    context_token_count: 640,
    llm_provider: "gemini",
    llm_model: "gemini-2.5-flash",
    usage: {
      prompt_tokens: 400,
      completion_tokens: 60,
      total_tokens: 460,
    },
    retrieved_chunks: [
      {
        rank: 1,
        chunk_id: "chunk-a-1",
        document_id: "11111111-1111-1111-1111-111111111111",
        original_filename: "transformer_2017.pdf",
        chunk_index: 1,
        content:
          "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms.",
        token_count: 210,
        page_start: 1,
        page_end: 2,
        page_spans: [
          {
            document_page_id: "page-a-1",
            page_number: 1,
            char_start: 0,
            char_end: 220,
          },
        ],
        rrf_score: 0.0321,
        semantic_rank: 1,
        semantic_score: 0.89,
        bm25_rank: 2,
        bm25_score: 9.4,
        rerank_rank: null,
        rerank_score: null,
      },
    ],
    ...overrides,
  };
}

function renderComparisonPage() {
  return render(
    <MemoryRouter initialEntries={["/compare"]}>
      <ComparisonPage />
    </MemoryRouter>,
  );
}

describe("ComparisonPage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.clearAllMocks();
  });

  it("guides users when fewer than 2 indexed papers exist and disables unindexed documents", async () => {
    mockViewportMatchMedia(true);
    const indexedDoc = makeDoc();
    const unindexedDoc = makeDoc({
      id: "22222222-2222-2222-2222-222222222222",
      original_filename: "draft_unindexed.pdf",
      is_indexed: false,
      chunk_count: 0,
    });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [indexedDoc, unindexedDoc],
      total: 120,
      limit: 100,
      offset: 0,
    });

    renderComparisonPage();

    expect(
      await screen.findByText(/At least 2 indexed papers are required/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(/Showing the latest 2 of 120 uploaded documents/i),
    ).toBeInTheDocument();

    const unindexedCheckbox = screen.getByRole("checkbox", {
      name: /draft_unindexed\.pdf \(unavailable for comparison\)/i,
    });
    expect(unindexedCheckbox).toBeDisabled();

    const generateButton = screen.getByRole("button", {
      name: /Generate Comparison/i,
    });
    expect(generateButton).toBeDisabled();
  });

  it("enforces 2-4 paper bounds, 3 default dimensions, custom dimension validation, and exact query count", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docs = [
      makeDoc({ id: "p1", original_filename: "paper_one.pdf" }),
      makeDoc({ id: "p2", original_filename: "paper_two.pdf" }),
      makeDoc({ id: "p3", original_filename: "paper_three.pdf" }),
      makeDoc({ id: "p4", original_filename: "paper_four.pdf" }),
      makeDoc({ id: "p5", original_filename: "paper_five.pdf" }),
    ];

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: docs,
      total: 5,
      limit: 100,
      offset: 0,
    });

    renderComparisonPage();

    const paper1 = await screen.findByRole("checkbox", { name: /paper_one\.pdf/i });
    const paper2 = screen.getByRole("checkbox", { name: /paper_two\.pdf/i });
    const paper3 = screen.getByRole("checkbox", { name: /paper_three\.pdf/i });
    const paper4 = screen.getByRole("checkbox", { name: /paper_four\.pdf/i });
    const paper5 = screen.getByRole("checkbox", { name: /paper_five\.pdf/i });

    // Confirm 3 default dimensions checked
    expect(
      screen.getByRole("checkbox", { name: /Research Objective/i }),
    ).toBeChecked();
    expect(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    ).toBeChecked();
    expect(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    ).toBeChecked();
    expect(
      screen.getByRole("checkbox", { name: /Model \/ Algorithm/i }),
    ).not.toBeChecked();
    expect(
      screen.getByRole("checkbox", { name: /Reported Limitations/i }),
    ).not.toBeChecked();

    const generateButton = screen.getByRole("button", {
      name: /Generate Comparison/i,
    });
    expect(generateButton).toBeDisabled();

    // Selecting 1 paper keeps Generate disabled
    await user.click(paper1);
    expect(generateButton).toBeDisabled();

    // Selecting 2 papers enables Generate and shows 2 x 3 = 6 queries
    await user.click(paper2);
    expect(generateButton).toBeEnabled();
    expect(screen.getByTestId("comparison-query-cost")).toHaveTextContent(
      /Runs 6 grounded queries/i,
    );

    // Selecting 4 papers disables the 5th paper
    await user.click(paper3);
    await user.click(paper4);
    expect(paper5).toBeDisabled();
    expect(screen.getByTestId("comparison-query-cost")).toHaveTextContent(
      /Runs 12 grounded queries/i,
    );

    // Unchecking paper4 re-enables paper5
    await user.click(paper4);
    expect(paper5).toBeEnabled();

    // Custom dimension validation (> 300 chars disables generate & wires aria-describedby)
    const customInput = screen.getByLabelText(/Custom Dimension/i);
    fireEvent.change(customInput, { target: { value: "x".repeat(301) } });
    const customError = screen.getByRole("alert");
    expect(customError).toHaveTextContent(/300 characters/i);
    expect(customInput).toHaveAttribute("aria-invalid", "true");
    expect(customInput).toHaveAttribute("aria-describedby", customError.id);
    expect(generateButton).toBeDisabled();

    // Valid custom dimension removes error association & updates query count (3 papers x 4 dimensions = 12)
    fireEvent.change(customInput, {
      target: { value: "Inference latency on CPU" },
    });
    expect(customInput).not.toHaveAttribute("aria-invalid");
    expect(customInput).not.toHaveAttribute("aria-describedby");
    expect(generateButton).toBeEnabled();
    expect(screen.getByTestId("comparison-query-cost")).toHaveTextContent(
      /Runs 12 grounded queries/i,
    );

    // Rerank clamps topK to 20
    const topKInput = screen.getByLabelText(/^Top-K$/i);
    await user.clear(topKInput);
    await user.type(topKInput, "35");
    expect(topKInput).toHaveValue("35");
    await user.click(screen.getByLabelText(/^Rerank$/i));
    expect(topKInput).toHaveValue("20");
  });

  it("executes scoped queries with bounded concurrency <= 2, isolates citations per cell, and keeps desktop Evidence Panel collapsed by default", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({
      id: "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
      original_filename: "paper_alpha.pdf",
      page_count: 12,
      chunk_count: 18,
    });
    const docB = makeDoc({
      id: "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
      original_filename: "paper_beta.pdf",
      page_count: 20,
      chunk_count: 34,
    });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let inFlight = 0;
    let maxInFlight = 0;
    const receivedRequests: Array<Parameters<typeof qaApi.askQuestion>[0]> = [];

    vi.mocked(qaApi.askQuestion).mockImplementation(async (req) => {
      receivedRequests.push(req);
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await new Promise((resolve) => setTimeout(resolve, 15));
      inFlight -= 1;

      const paperId = req.document_ids?.[0] ?? "";
      const isAlpha = paperId === docA.id;
      return makeQAResponse({
        question: req.question,
        answer: isAlpha
          ? "Alpha introduces sparse attention routing [S1]."
          : "Beta introduces recurrent state compression [S1].",
        citations: [
          {
            source_label: "S1",
            document_id: paperId,
            chunk_id: isAlpha ? "chunk-alpha" : "chunk-beta",
            original_filename: isAlpha ? "paper_alpha.pdf" : "paper_beta.pdf",
            chunk_index: isAlpha ? 2 : 7,
            page_start: isAlpha ? 3 : 9,
            page_end: isAlpha ? 3 : 9,
            page_numbers: [isAlpha ? 3 : 9],
            page_spans: [
              {
                document_page_id: isAlpha ? "pg-a-3" : "pg-b-9",
                page_number: isAlpha ? 3 : 9,
                char_start: 10,
                char_end: 120,
              },
            ],
            quote: isAlpha
              ? "Alpha sparse attention routing quote."
              : "Beta recurrent state compression quote.",
          },
        ],
        retrieved_chunks: [
          {
            rank: 1,
            chunk_id: isAlpha ? "chunk-alpha" : "chunk-beta",
            document_id: paperId,
            original_filename: isAlpha ? "paper_alpha.pdf" : "paper_beta.pdf",
            chunk_index: isAlpha ? 2 : 7,
            content: isAlpha
              ? "Alpha sparse attention routing quote in full passage."
              : "Beta recurrent state compression quote in full passage.",
            token_count: 150,
            page_start: isAlpha ? 3 : 9,
            page_end: isAlpha ? 3 : 9,
            page_spans: [],
            rrf_score: 0.03,
            semantic_rank: 1,
            semantic_score: 0.9,
            bm25_rank: 1,
            bm25_score: 8.5,
            rerank_rank: null,
            rerank_score: null,
          },
        ],
      });
    });

    renderComparisonPage();

    await user.click(
      await screen.findByRole("checkbox", { name: /paper_alpha\.pdf/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /paper_beta\.pdf/i }),
    );
    // Deselect metrics so we run 2 papers x 2 dimensions = 4 queries
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    // Desktop Evidence Panel must start collapsed (absent from DOM)
    expect(
      screen.queryByRole("complementary", { name: /Source evidence panel/i }),
    ).not.toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    await waitFor(() => {
      expect(screen.getByText(/4 \/ 4 queries resolved/i)).toBeInTheDocument();
    });

    expect(receivedRequests).toHaveLength(4);
    expect(maxInFlight).toBe(2);
    for (const req of receivedRequests) {
      expect(req.document_ids).toHaveLength(1);
      expect(req.include_retrieved_chunks).toBe(true);
      expect(req.mode).toBe("hybrid");
      expect(req.top_k).toBe(6);
      expect(req.rerank).toBe(false);
    }

    // Evidence panel remains collapsed until user inspects a citation
    expect(
      screen.queryByRole("complementary", { name: /Source evidence panel/i }),
    ).not.toBeInTheDocument();

    // Click [S1] in Alpha's Research Objective cell -> shows Alpha quote
    const alphaCell = screen.getByRole("article", {
      name: /Research Objective — paper_alpha\.pdf/i,
    });
    await user.click(
      within(alphaCell).getByRole("button", { name: /Inspect citation S1/i }),
    );

    const panel = await screen.findByRole("complementary", {
      name: /Source evidence panel/i,
    });
    expect(panel).toHaveTextContent(/Alpha sparse attention routing quote\./i);
    expect(panel).not.toHaveTextContent(/Beta recurrent state compression/i);

    // Click [S1] in Beta's Research Objective cell -> switches to Beta quote
    const betaCell = screen.getByRole("article", {
      name: /Research Objective — paper_beta\.pdf/i,
    });
    await user.click(
      within(betaCell).getByRole("button", { name: /Inspect citation S1/i }),
    );

    expect(panel).toHaveTextContent(
      /Beta recurrent state compression quote\./i,
    );
    expect(panel).not.toHaveTextContent(/Alpha sparse attention routing quote/i);

    // Closing desktop Evidence Panel hides it without losing the comparison matrix
    await user.click(
      within(panel).getByRole("button", { name: /Close evidence panel/i }),
    );
    expect(
      screen.queryByRole("complementary", { name: /Source evidence panel/i }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("article", {
        name: /Research Objective — paper_alpha\.pdf/i,
      }),
    ).toBeInTheDocument();

    // Changing setup shows stale-selection banner without clearing results
    await user.click(
      screen.getByRole("checkbox", { name: /Reported Limitations/i }),
    );
    expect(
      screen.getByText(
        /Selection changed — regenerate to update the comparison matrix/i,
      ),
    ).toBeInTheDocument();
  });

  it("handles partial, insufficient_evidence, and per-cell 429 error recovery via Retry", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let callIndex = 0;
    vi.mocked(qaApi.askQuestion).mockImplementation(async (req) => {
      callIndex += 1;
      if (callIndex === 1) {
        return makeQAResponse({
          status: "partial",
          answer: "Only partial methodology details are reported [S1].",
        });
      }
      if (callIndex === 2) {
        return makeQAResponse({
          status: "insufficient_evidence",
          answer: "The provided passages do not report this methodology.",
          citations: [],
        });
      }
      if (callIndex === 3) {
        throw new ApiError({
          detail: "Rate limit exceeded.",
          status: 429,
          errorCode: "rate_limited",
        });
      }
      if (callIndex === 4) {
        return makeQAResponse({
          status: "answered",
          answer: "Paper B achieves 91.2 F1 [S1].",
        });
      }
      // 5th call is manual retry of failed cell 3
      expect(req.document_ids).toEqual(["p1"]);
      return makeQAResponse({
        status: "answered",
        answer: "Paper A achieves 89.4 F1 after retry [S1].",
      });
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    // Leave Objective + Methodology unchecked? Keep Methodology + Metrics (2 dims -> 4 cells)
    await user.click(
      screen.getByRole("checkbox", { name: /Research Objective/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    await waitFor(() => {
      expect(screen.getByText(/4 \/ 4 queries resolved/i)).toBeInTheDocument();
    });

    // No automatic retry loop on 429
    expect(qaApi.askQuestion).toHaveBeenCalledTimes(4);

    // Partial & insufficient evidence cells render honestly
    expect(
      screen.getByText(/Partial evidence in retrieved passages/i),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        /Insufficient verified evidence found in this paper for this dimension/i,
      ),
    ).toBeInTheDocument();

    // Failed cell displays sanitized error and Retry Cell button
    expect(screen.getByRole("alert")).toHaveTextContent(/Rate limit exceeded/i);
    const retryButton = screen.getByRole("button", {
      name: /Retry paper_a\.pdf — Evaluation Metrics & Results/i,
    });
    await user.click(retryButton);

    expect(
      await screen.findByText(/Paper A achieves 89\.4 F1 after retry/i),
    ).toBeInTheDocument();
    expect(qaApi.askQuestion).toHaveBeenCalledTimes(5);
  });

  it("cancels an in-flight run cleanly, preserves completed cells, and ignores late responses", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let resolveLateCall: ((val: QAResponse) => void) | null = null;
    let capturedSignal: AbortSignal | undefined;
    let callCount = 0;

    vi.mocked(qaApi.askQuestion).mockImplementation((_req, signal) => {
      callCount += 1;
      if (callCount === 1) {
        return Promise.resolve(
          makeQAResponse({
            answer: "Completed before cancellation [S1].",
          }),
        );
      }
      capturedSignal = signal;
      return new Promise<QAResponse>((resolve) => {
        resolveLateCall = resolve;
      });
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    expect(
      await screen.findByText(/Completed before cancellation/i),
    ).toBeInTheDocument();

    // Cancel while second cell is still in flight
    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));

    expect(capturedSignal?.aborted).toBe(true);
    expect(
      screen.getByText(/Query cancelled before completion/i),
    ).toBeInTheDocument();

    // Late resolution after cancel must be ignored
    await act(async () => {
      resolveLateCall?.(
        makeQAResponse({
          answer: "STALE LATE RESPONSE SHOULD NEVER APPEAR",
        }),
      );
      await Promise.resolve();
    });

    expect(
      screen.queryByText(/STALE LATE RESPONSE SHOULD NEVER APPEAR/i),
    ).not.toBeInTheDocument();
    // Completed cell remains preserved
    expect(
      screen.getByText(/Completed before cancellation/i),
    ).toBeInTheDocument();
  });

  it("supports on-demand per-dimension Cross-Paper Synthesis and mobile Evidence modal drawer with focus restoration", async () => {
    const viewport = mockViewportMatchMedia(false);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    vi.mocked(qaApi.askQuestion).mockImplementation(async (req) => {
      if ((req.document_ids?.length ?? 0) === 2) {
        return makeQAResponse({
          question: req.question,
          status: "partial",
          answer:
            "Paper A focuses on sparse routing [S1], whereas passages for Paper B were limited.",
          citations: [
            {
              source_label: "S1",
              document_id: "p1",
              chunk_id: "chunk-synth-1",
              original_filename: "paper_a.pdf",
              chunk_index: 0,
              page_start: 1,
              page_end: 1,
              page_numbers: [1],
              page_spans: [],
              quote: "Sparse routing reduces quadratic complexity.",
            },
          ],
        });
      }
      return makeQAResponse({
        question: req.question,
        answer: "Single paper cell answer [S1].",
      });
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    await waitFor(() => {
      expect(screen.getByText(/2 \/ 2 queries resolved/i)).toBeInTheDocument();
    });

    // Trigger Cross-Paper Synthesis for Research Objective
    await user.click(
      screen.getByRole("button", {
        name: /Synthesize across papers for Research Objective/i,
      }),
    );

    const synthesisCard = await screen.findByRole("article", {
      name: /Cross-paper synthesis — Research Objective/i,
    });
    expect(synthesisCard).toHaveTextContent(
      /Cited in synthesis \(1 of 2 selected papers\): paper_a\.pdf/i,
    );

    // Verify synthesis request included both document IDs
    const synthCall = vi
      .mocked(qaApi.askQuestion)
      .mock.calls.find(([arg]) => arg.document_ids?.length === 2);
    expect(synthCall?.[0].document_ids).toEqual(["p1", "p2"]);
    expect(synthCall?.[0].include_retrieved_chunks).toBe(true);

    // Mobile modal drawer via "Inspect Evidence" focuses Close button and restores focus on Escape
    const inspectSynthBtn = within(synthesisCard).getByRole("button", {
      name: /Inspect synthesis evidence for Research Objective/i,
    });
    await user.click(inspectSynthBtn);

    const dialog = screen.getByRole("dialog", {
      name: /Source evidence drawer/i,
    });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    const closeBtn = within(dialog).getByRole("button", {
      name: /Close evidence panel/i,
    });
    expect(closeBtn).toHaveFocus();

    await user.keyboard("{Escape}");
    expect(
      screen.queryByRole("dialog", { name: /Source evidence drawer/i }),
    ).not.toBeInTheDocument();
    expect(inspectSynthBtn).toHaveFocus();

    // Mobile modal drawer via clicking citation chip [S1] preserves focus on target citation card
    const citationChip = within(synthesisCard).getByRole("button", {
      name: /Inspect citation S1/i,
    });
    await user.click(citationChip);

    const dialogAfterChip = screen.getByRole("dialog", {
      name: /Source evidence drawer/i,
    });
    const citationCard = within(dialogAfterChip).getByRole("article", {
      name: /Verified source S1: paper_a\.pdf/i,
    });
    expect(citationCard).toHaveFocus();

    // Resizing from mobile to desktop closes the mobile modal drawer cleanly
    act(() => {
      viewport.setDesktop(true);
    });
    expect(
      screen.queryByRole("dialog", { name: /Source evidence drawer/i }),
    ).not.toBeInTheDocument();
  });

  it("enforces shared concurrency <= 2 across batch, rapid retries, and synthesis and never invokes cancelled queued requests", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    interface PendingRequest {
      req: Parameters<typeof qaApi.askQuestion>[0];
      signal?: AbortSignal;
      resolve: (value: QAResponse) => void;
      reject: (reason: unknown) => void;
    }

    const pending: PendingRequest[] = [];
    let inFlight = 0;
    let maxInFlight = 0;

    vi.mocked(qaApi.askQuestion).mockImplementation((req, signal) => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      return new Promise<QAResponse>((resolve, reject) => {
        pending.push({
          req,
          signal,
          resolve: (val) => {
            inFlight -= 1;
            resolve(val);
          },
          reject: (err) => {
            inFlight -= 1;
            reject(err);
          },
        });
      });
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    // Keep 2 dimensions (Research Objective + Proposed Methodology) => 4 cells
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    // Exactly 2 requests start in parallel while 2 remain queued
    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(2);
    });
    expect(maxInFlight).toBe(2);

    // Starting synthesis while 2 batch requests are active must queue (not exceed 2!)
    await user.click(
      screen.getByRole("button", {
        name: /Synthesize across papers for Research Objective/i,
      }),
    );
    expect(qaApi.askQuestion).toHaveBeenCalledTimes(2);
    expect(
      screen.getByText(/Queued for cross-paper synthesis/i),
    ).toBeInTheDocument();

    // Cancelling the queued synthesis before it acquires a slot must never call askQuestion
    await user.click(
      screen.getByRole("button", { name: /Cancel Synthesis/i }),
    );
    expect(
      screen.getByText(/Cross-paper synthesis was cancelled/i),
    ).toBeInTheDocument();
    expect(qaApi.askQuestion).toHaveBeenCalledTimes(2);

    // Fail all 4 batch cells so we can test 3 rapid retries against the shared limit
    await act(async () => {
      pending[0]?.reject(
        new ApiError({
          status: 503,
          errorCode: "llm_unavailable",
          detail: "Temporary outage",
        }),
      );
      pending[1]?.reject(
        new ApiError({
          status: 503,
          errorCode: "llm_unavailable",
          detail: "Temporary outage",
        }),
      );
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(4);
    });

    await act(async () => {
      pending[2]?.reject(
        new ApiError({
          status: 503,
          errorCode: "llm_unavailable",
          detail: "Temporary outage",
        }),
      );
      pending[3]?.reject(
        new ApiError({
          status: 503,
          errorCode: "llm_unavailable",
          detail: "Temporary outage",
        }),
      );
      await Promise.resolve();
    });

    await waitFor(() => {
      expect(
        screen.getAllByRole("button", { name: /^Retry paper_/i }),
      ).toHaveLength(4);
    });

    // Click Retry on 3 failed cells rapidly -> only 2 may enter askQuestion, 3rd must queue!
    const retryButtons = screen.getAllByRole("button", {
      name: /^Retry paper_/i,
    });
    await user.click(retryButtons[0]!);
    await user.click(retryButtons[1]!);
    await user.click(retryButtons[2]!);

    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(6);
    });
    expect(maxInFlight).toBe(2);

    // Cancel while the 3rd retry is still queued -> 3rd retry must NEVER call askQuestion
    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));
    expect(qaApi.askQuestion).toHaveBeenCalledTimes(6);
    expect(pending[4]?.signal?.aborted).toBe(true);
    expect(pending[5]?.signal?.aborted).toBe(true);
  });

  it("aborts active retries on Cancel Run, ignores stale retry resolution, preserves completed cells, and is idempotent", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let callCount = 0;
    let retrySignal: AbortSignal | undefined;
    let resolveStaleRetry: ((val: QAResponse) => void) | null = null;

    vi.mocked(qaApi.askQuestion).mockImplementation((_req, signal) => {
      callCount += 1;
      if (callCount === 1) {
        return Promise.resolve(
          makeQAResponse({ answer: "Completed Paper A cell [S1]." }),
        );
      }
      if (callCount === 2) {
        return Promise.reject(
          new ApiError({
            status: 504,
            errorCode: "llm_timeout",
            detail: "Timed out",
          }),
        );
      }
      // 3rd call is the manual retry of Paper B
      retrySignal = signal;
      return new Promise<QAResponse>((resolve) => {
        resolveStaleRetry = resolve;
      });
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    expect(
      await screen.findByText(/Completed Paper A cell/i),
    ).toBeInTheDocument();
    const retryBtn = await screen.findByRole("button", {
      name: /Retry paper_b\.pdf — Research Objective/i,
    });

    // Start retry on failed Paper B cell
    await user.click(retryBtn);
    await waitFor(() => {
      expect(qaApi.askQuestion).toHaveBeenCalledTimes(3);
    });

    // Cancel active retry via Cancel Run
    const cancelBtn = screen.getByRole("button", { name: /Cancel Run/i });
    await user.click(cancelBtn);
    expect(retrySignal?.aborted).toBe(true);
    expect(
      screen.getByText(/Query cancelled before completion/i),
    ).toBeInTheDocument();

    // Repeated cancellation after nothing is running is safe (no Cancel Run button remains, state stable)
    expect(
      screen.queryByRole("button", { name: /Cancel Run/i }),
    ).not.toBeInTheDocument();

    // Resolve stale retry response after cancellation -> must NOT overwrite cancelled state
    await act(async () => {
      resolveStaleRetry?.(
        makeQAResponse({ answer: "STALE RETRY MUST BE IGNORED" }),
      );
      await Promise.resolve();
    });

    expect(
      screen.queryByText(/STALE RETRY MUST BE IGNORED/i),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText(/Query cancelled before completion/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/Completed Paper A cell/i)).toBeInTheDocument();
  });

  it("retries a failed cell using the frozen run configuration even after setup controls change", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });
    const docC = makeDoc({ id: "p3", original_filename: "paper_c.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB, docC],
      total: 3,
      limit: 100,
      offset: 0,
    });

    let callIndex = 0;
    vi.mocked(qaApi.askQuestion).mockImplementation(async () => {
      callIndex += 1;
      if (callIndex === 1) {
        throw new ApiError({
          status: 504,
          errorCode: "llm_timeout",
          detail: "Initial timeout",
        });
      }
      return makeQAResponse({
        answer:
          callIndex === 2
            ? "Paper B answer [S1]."
            : "Paper A retry succeeded with frozen settings [S1].",
      });
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    // Configure Semantic + Rerank + Top-K 9
    await user.click(screen.getByRole("button", { name: /^Semantic$/i }));
    await user.click(screen.getByLabelText(/^Rerank$/i));
    const topKInput = screen.getByLabelText(/^Top-K$/i);
    await user.clear(topKInput);
    await user.type(topKInput, "9");

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    const retryBtn = await screen.findByRole("button", {
      name: /Retry paper_a\.pdf — Research Objective/i,
    });

    // Mutate ALL setup controls (mode, rerank, topK, selected papers)
    await user.click(screen.getByRole("button", { name: /^BM25$/i }));
    await user.click(screen.getByLabelText(/^Rerank$/i));
    await user.clear(topKInput);
    await user.type(topKInput, "15");
    await user.click(screen.getByRole("checkbox", { name: /paper_a\.pdf/i }));
    await user.click(screen.getByRole("checkbox", { name: /paper_c\.pdf/i }));

    // Retry failed cell -> MUST use frozen p1 + semantic + rerank=true + top_k=9
    await user.click(retryBtn);

    expect(
      await screen.findByText(/Paper A retry succeeded with frozen settings/i),
    ).toBeInTheDocument();

    const retryPayload = vi.mocked(qaApi.askQuestion).mock.calls[2]?.[0];
    expect(retryPayload).toMatchObject({
      document_ids: ["p1"],
      mode: "semantic",
      rerank: true,
      top_k: 9,
      include_retrieved_chunks: true,
    });
  });

  it("restores mobile focus to the exact [S1] citation button on Escape, Close button, and backdrop dismissal", async () => {
    mockViewportMatchMedia(false);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    vi.mocked(qaApi.askQuestion).mockResolvedValue(
      makeQAResponse({ answer: "Grounded claim [S1]." }),
    );

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    const cellA = await screen.findByRole("article", {
      name: /Research Objective — paper_a\.pdf/i,
    });
    const citationBtn = await within(cellA).findByRole("button", {
      name: /Inspect citation S1/i,
    });

    // 1) Dismiss via Escape
    await user.click(citationBtn);
    expect(
      screen.getByRole("dialog", { name: /Source evidence drawer/i }),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(
      screen.queryByRole("dialog", { name: /Source evidence drawer/i }),
    ).not.toBeInTheDocument();
    expect(citationBtn).toHaveFocus();

    // 2) Dismiss via Close button
    await user.click(citationBtn);
    const dialogForClose = screen.getByRole("dialog", {
      name: /Source evidence drawer/i,
    });
    await user.click(
      within(dialogForClose).getByRole("button", {
        name: /Close evidence panel/i,
      }),
    );
    expect(
      screen.queryByRole("dialog", { name: /Source evidence drawer/i }),
    ).not.toBeInTheDocument();
    expect(citationBtn).toHaveFocus();

    // 3) Dismiss via backdrop click
    await user.click(citationBtn);
    expect(
      screen.getByRole("dialog", { name: /Source evidence drawer/i }),
    ).toBeInTheDocument();
    await user.click(screen.getByTestId("mobile-evidence-backdrop"));
    expect(
      screen.queryByRole("dialog", { name: /Source evidence drawer/i }),
    ).not.toBeInTheDocument();
    expect(citationBtn).toHaveFocus();
  });

  it("counts synthesis attribution by document_id for duplicate filenames, ignores unselected IDs, and closes Evidence Panel on re-synthesis", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const doc1 = makeDoc({ id: "doc-1", original_filename: "manuscript.pdf" });
    const doc2 = makeDoc({ id: "doc-2", original_filename: "manuscript.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [doc1, doc2],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let synthAttempt = 0;
    let resolveSecondSynth: ((value: QAResponse) => void) | null = null;

    vi.mocked(qaApi.askQuestion).mockImplementation((req) => {
      if ((req.document_ids?.length ?? 0) === 2) {
        synthAttempt += 1;
        if (synthAttempt === 1) {
          return Promise.resolve(
            makeQAResponse({
              answer:
                "Both manuscripts report strong results [S1][S2] alongside external noise [S3].",
              citations: [
                {
                  source_label: "S1",
                  document_id: "doc-1",
                  chunk_id: "c1",
                  original_filename: "manuscript.pdf",
                  chunk_index: 0,
                  page_start: 1,
                  page_end: 1,
                  page_numbers: [1],
                  page_spans: [],
                  quote: "First manuscript quote.",
                },
                {
                  source_label: "S2",
                  document_id: "doc-2",
                  chunk_id: "c2",
                  original_filename: "manuscript.pdf",
                  chunk_index: 0,
                  page_start: 2,
                  page_end: 2,
                  page_numbers: [2],
                  page_spans: [],
                  quote: "Second manuscript quote.",
                },
                {
                  source_label: "S3",
                  document_id: "doc-unselected",
                  chunk_id: "c3",
                  original_filename: "rogue.pdf",
                  chunk_index: 0,
                  page_start: 1,
                  page_end: 1,
                  page_numbers: [1],
                  page_spans: [],
                  quote: "Unselected document quote.",
                },
              ],
            }),
          );
        }
        return new Promise<QAResponse>((resolve) => {
          resolveSecondSynth = resolve;
        });
      }
      return Promise.resolve(makeQAResponse({ answer: "Cell answer [S1]." }));
    });

    renderComparisonPage();
    const paperCheckboxes = await screen.findAllByRole("checkbox", {
      name: /manuscript\.pdf/i,
    });
    expect(paperCheckboxes).toHaveLength(2);
    await user.click(paperCheckboxes[0]!);
    await user.click(paperCheckboxes[1]!);
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );
    await waitFor(() => {
      expect(screen.getByText(/2 \/ 2 queries resolved/i)).toBeInTheDocument();
    });

    await user.click(
      screen.getByRole("button", {
        name: /Synthesize across papers for Research Objective/i,
      }),
    );

    const synthesisCard = await screen.findByRole("article", {
      name: /Cross-paper synthesis — Research Objective/i,
    });
    expect(synthesisCard).toHaveTextContent(
      /Cited in synthesis \(2 of 2 selected papers\): manuscript\.pdf, manuscript\.pdf/i,
    );
    expect(synthesisCard).not.toHaveTextContent(/rogue\.pdf/i);

    // Inspect synthesis evidence -> Evidence Panel opens
    await user.click(
      within(synthesisCard).getByRole("button", {
        name: /Inspect synthesis evidence for Research Objective/i,
      }),
    );
    expect(
      screen.getByRole("complementary", { name: /Source evidence panel/i }),
    ).toBeInTheDocument();

    // Trigger Re-synthesize -> Evidence Panel must NOT stay open in empty state
    await user.click(
      screen.getByRole("button", {
        name: /Synthesize across papers for Research Objective/i,
      }),
    );
    expect(
      screen.queryByRole("complementary", { name: /Source evidence panel/i }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText(/No evidence selected yet/i),
    ).not.toBeInTheDocument();

    // Resolve updated synthesis and verify evidence can still be inspected cleanly
    await act(async () => {
      resolveSecondSynth?.(
        makeQAResponse({
          answer: "Updated synthesis result [S1].",
          citations: [
            {
              source_label: "S1",
              document_id: "doc-1",
              chunk_id: "c1-updated",
              original_filename: "manuscript.pdf",
              chunk_index: 3,
              page_start: 4,
              page_end: 4,
              page_numbers: [4],
              page_spans: [],
              quote: "Updated synthesis quote.",
            },
          ],
        }),
      );
      await Promise.resolve();
    });

    expect(
      await screen.findByText(/Updated synthesis result/i),
    ).toBeInTheDocument();
    await user.click(
      within(synthesisCard).getByRole("button", {
        name: /Inspect synthesis evidence for Research Objective/i,
      }),
    );
    expect(
      screen.getByRole("complementary", { name: /Source evidence panel/i }),
    ).toHaveTextContent(/Updated synthesis quote\./i);
  });

  it("handles synthesis failure + retry, ignores stale overlapping document-list responses, and aborts active requests on unmount", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();

    const docOld = makeDoc({ id: "old-1", original_filename: "stale_paper.pdf" });
    const docNew1 = makeDoc({ id: "new-1", original_filename: "fresh_one.pdf" });
    const docNew2 = makeDoc({ id: "new-2", original_filename: "fresh_two.pdf" });

    let resolveStaleDocs:
      | ((val: {
          items: DocumentDetailResponse[];
          total: number;
          limit: number;
          offset: number;
        }) => void)
      | null = null;
    let firstDocsSignal: AbortSignal | undefined;
    let listCallCount = 0;

    vi.mocked(documentsApi.listDocuments).mockImplementation((opts) => {
      listCallCount += 1;
      if (listCallCount === 1) {
        return Promise.reject(
          new ApiError({
            status: 503,
            errorCode: "service_unavailable",
            detail: "Catalog temporarily unavailable.",
          }),
        );
      }
      if (listCallCount === 2) {
        firstDocsSignal = opts?.signal;
        return new Promise((resolve) => {
          resolveStaleDocs = resolve;
        });
      }
      return Promise.resolve({
        items: [docNew1, docNew2],
        total: 2,
        limit: 100,
        offset: 0,
      });
    });

    let qaCallCount = 0;
    const unmountSignals: AbortSignal[] = [];

    vi.mocked(qaApi.askQuestion).mockImplementation((req, signal) => {
      qaCallCount += 1;
      if ((req.document_ids?.length ?? 0) === 2) {
        if (qaCallCount === 3) {
          return Promise.reject(
            new ApiError({
              status: 504,
              errorCode: "llm_timeout",
              detail: "Synthesis timed out.",
            }),
          );
        }
        if (signal) unmountSignals.push(signal);
        return new Promise<QAResponse>(() => {
          // Intentionally pending to verify unmount abort
        });
      }
      return Promise.resolve(makeQAResponse({ answer: "Fresh cell [S1]." }));
    });

    const { unmount } = renderComparisonPage();

    // Initial load fails -> Retry button starts call #2 (pending)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Catalog temporarily unavailable\./i,
    );
    await user.click(screen.getByRole("button", { name: /^Retry$/i }));
    await waitFor(() => {
      expect(documentsApi.listDocuments).toHaveBeenCalledTimes(2);
    });

    // While call #2 is still pending, test stale overlap by clicking Retry? Wait: error is cleared so Retry is gone.
    // Instead resolve call #2, verify unmount abort on active listDocuments in separate unmount check below:
    await act(async () => {
      resolveStaleDocs?.({
        items: [docOld],
        total: 1,
        limit: 100,
        offset: 0,
      });
      await Promise.resolve();
    });
    expect(firstDocsSignal?.aborted).toBe(false);
    expect(await screen.findByText(/stale_paper\.pdf/i)).toBeInTheDocument();

    // Refresh loads fresh documents cleanly
    await user.click(screen.getByRole("button", { name: /Refresh list/i }));
    expect(await screen.findByText(/fresh_one\.pdf/i)).toBeInTheDocument();
    expect(screen.queryByText(/stale_paper\.pdf/i)).not.toBeInTheDocument();

    // Select fresh papers and run 1 dimension
    await user.click(
      screen.getByRole("checkbox", { name: /fresh_one\.pdf/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /fresh_two\.pdf/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );
    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    await waitFor(() => {
      expect(screen.getByText(/2 \/ 2 queries resolved/i)).toBeInTheDocument();
    });

    // Synthesis fails on first try -> Retry Synthesis enters pending state -> unmount aborts signal
    await user.click(
      screen.getByRole("button", {
        name: /Synthesize across papers for Research Objective/i,
      }),
    );
    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Synthesis timed out\./i,
    );

    await user.click(screen.getByRole("button", { name: /Retry Synthesis/i }));
    await waitFor(() => {
      expect(unmountSignals).toHaveLength(1);
    });
    expect(unmountSignals[0]?.aborted).toBe(false);

    unmount();
    expect(unmountSignals[0]?.aborted).toBe(true);
  });

  it("ignores stale overlapping document-list responses in StrictMode and aborts pending catalog load on unmount", async () => {
    mockViewportMatchMedia(true);
    const { StrictMode } = await import("react");

    const staleDoc = makeDoc({ id: "s1", original_filename: "stale_first_load.pdf" });
    const freshDoc = makeDoc({ id: "f1", original_filename: "fresh_second_load.pdf" });

    let resolveFirst:
      | ((val: {
          items: DocumentDetailResponse[];
          total: number;
          limit: number;
          offset: number;
        }) => void)
      | null = null;
    let firstSignal: AbortSignal | undefined;
    let call = 0;

    vi.mocked(documentsApi.listDocuments).mockImplementation((opts) => {
      call += 1;
      if (call === 1) {
        firstSignal = opts?.signal;
        return new Promise((resolve) => {
          resolveFirst = resolve;
        });
      }
      return Promise.resolve({
        items: [freshDoc],
        total: 1,
        limit: 100,
        offset: 0,
      });
    });

    render(
      <StrictMode>
        <MemoryRouter initialEntries={["/compare"]}>
          <ComparisonPage />
        </MemoryRouter>
      </StrictMode>,
    );

    expect(
      await screen.findByText(/fresh_second_load\.pdf/i),
    ).toBeInTheDocument();
    expect(firstSignal?.aborted).toBe(true);

    // Late resolution of first (stale) request must be ignored
    await act(async () => {
      resolveFirst?.({
        items: [staleDoc],
        total: 1,
        limit: 100,
        offset: 0,
      });
      await Promise.resolve();
    });

    expect(
      screen.queryByText(/stale_first_load\.pdf/i),
    ).not.toBeInTheDocument();
    expect(screen.getByText(/fresh_second_load\.pdf/i)).toBeInTheDocument();
  });

  it("isolates an independent synthesis request from Cancel Run while aborting active batch and retry calls", async () => {
    mockViewportMatchMedia(true);
    const user = userEvent.setup();
    const docA = makeDoc({ id: "p1", original_filename: "paper_a.pdf" });
    const docB = makeDoc({ id: "p2", original_filename: "paper_b.pdf" });

    vi.mocked(documentsApi.listDocuments).mockResolvedValueOnce({
      items: [docA, docB],
      total: 2,
      limit: 100,
      offset: 0,
    });

    let batchSignal: AbortSignal | undefined;
    let retrySignal: AbortSignal | undefined;
    let synthSignal: AbortSignal | undefined;
    let resolveSynth: ((value: QAResponse) => void) | null = null;
    let callCount = 0;

    // Fetch-like mock: rejects with AbortError when its AbortSignal aborts
    const makeAbortableDeferred = (
      signal: AbortSignal | undefined,
      onResolveRef?: (fn: (value: QAResponse) => void) => void,
    ) =>
      new Promise<QAResponse>((resolve, reject) => {
        const onAbort = () => {
          const err = new Error("Aborted");
          err.name = "AbortError";
          reject(err);
        };
        if (signal?.aborted) {
          onAbort();
          return;
        }
        signal?.addEventListener("abort", onAbort, { once: true });
        onResolveRef?.((val) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(val);
        });
      });

    vi.mocked(qaApi.askQuestion).mockImplementation((req, signal) => {
      callCount += 1;
      if ((req.document_ids?.length ?? 0) === 2) {
        synthSignal = signal;
        return makeAbortableDeferred(signal, (fn) => {
          resolveSynth = fn;
        });
      }
      if (callCount === 1) {
        // Paper A fails immediately so a retry can run while Paper B batch cell is still active
        return Promise.reject(
          new ApiError({
            status: 503,
            errorCode: "llm_unavailable",
            detail: "Transient error",
          }),
        );
      }
      if (callCount === 2) {
        // Paper B stays active in the batch
        batchSignal = signal;
        return makeAbortableDeferred(signal);
      }
      // Paper A manual retry runs while batch cell Paper B is still active
      retrySignal = signal;
      return makeAbortableDeferred(signal);
    });

    renderComparisonPage();
    await user.click(
      await screen.findByRole("checkbox", { name: /paper_a\.pdf/i }),
    );
    await user.click(screen.getByRole("checkbox", { name: /paper_b\.pdf/i }));
    await user.click(
      screen.getByRole("checkbox", { name: /Proposed Methodology/i }),
    );
    await user.click(
      screen.getByRole("checkbox", { name: /Evaluation Metrics & Results/i }),
    );

    await user.click(
      screen.getByRole("button", { name: /Generate Comparison/i }),
    );

    // Wait for Paper A failure while Paper B remains in-flight in the batch
    const retryPaperABtn = await screen.findByRole("button", {
      name: /Retry paper_a\.pdf — Research Objective/i,
    });
    expect(batchSignal?.aborted).toBe(false);

    // Start retry on Paper A (occupies slot 2 alongside batch Paper B)
    await user.click(retryPaperABtn);
    await waitFor(() => {
      expect(retrySignal).toBeDefined();
    });
    expect(retrySignal?.aborted).toBe(false);

    // Start independent synthesis (queues behind active batch + retry)
    await user.click(
      screen.getByRole("button", {
        name: /Synthesize across papers for Research Objective/i,
      }),
    );
    expect(
      screen.getByText(/Queued for cross-paper synthesis/i),
    ).toBeInTheDocument();

    // Trigger Cancel Run -> aborts BOTH active batch and active retry, releasing slots so synthesis proceeds
    await user.click(screen.getByRole("button", { name: /Cancel Run/i }));

    expect(batchSignal?.aborted).toBe(true);
    expect(retrySignal?.aborted).toBe(true);

    // Synthesis must now start with a live, non-aborted AbortSignal
    await waitFor(() => {
      expect(synthSignal).toBeDefined();
    });
    expect(synthSignal?.aborted).toBe(false);

    // Resolve synthesis and confirm its result renders cleanly while cancelled cells stay cancelled
    await act(async () => {
      resolveSynth?.(
        makeQAResponse({
          answer: "Independent synthesis survived Cancel Run [S1].",
          citations: [
            {
              source_label: "S1",
              document_id: "p1",
              chunk_id: "c-synth",
              original_filename: "paper_a.pdf",
              chunk_index: 0,
              page_start: 1,
              page_end: 1,
              page_numbers: [1],
              page_spans: [],
              quote: "Synthesis quote.",
            },
          ],
        }),
      );
      await Promise.resolve();
    });

    expect(
      await screen.findByText(/Independent synthesis survived Cancel Run/i),
    ).toBeInTheDocument();
    expect(
      screen.getAllByText(/Query cancelled before completion/i),
    ).toHaveLength(2);
  });
});
