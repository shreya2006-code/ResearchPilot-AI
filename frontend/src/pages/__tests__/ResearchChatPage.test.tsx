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
import { ResearchControls } from "../../components/chat/ResearchControls";
import type {
  DocumentDetailResponse,
  QAResponse,
} from "../../types/api";
import { ResearchChatPage } from "../ResearchChatPage";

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
    chunk_count: 20,
    total_tokens: 6000,
    embedding_model: "BAAI/bge-small-en-v1.5",
    ...overrides,
  };
}

function makeQAResponse(overrides: Partial<QAResponse> = {}): QAResponse {
  return {
    question: "How does multi-head attention work?",
    status: "answered",
    answer:
      "Multi-head attention projects queries, keys, and values in parallel [S1] and achieves 28.4 BLEU [S2] on [0, 1] normalized scales.",
    citations: [
      {
        source_label: "S1",
        document_id: "11111111-1111-1111-1111-111111111111",
        chunk_id: "chunk-1",
        original_filename: "attention_paper.pdf",
        chunk_index: 2,
        page_start: 3,
        page_end: 4,
        page_numbers: [3, 4],
        page_spans: [
          {
            document_page_id: "page-3",
            page_number: 3,
            char_start: 100,
            char_end: 420,
          },
        ],
        quote: "Multi-head attention allows the model to jointly attend.",
      },
      {
        source_label: "S2",
        document_id: "22222222-2222-2222-2222-222222222222",
        chunk_id: "chunk-2",
        original_filename: "wmt_results.pdf",
        chunk_index: 5,
        page_start: 8,
        page_end: 8,
        page_numbers: [8],
        page_spans: [
          {
            document_page_id: "page-8",
            page_number: 8,
            char_start: 20,
            char_end: 210,
          },
        ],
        quote: "The Transformer achieves 28.4 BLEU on WMT 2014.",
      },
    ],
    retrieval_mode: "hybrid",
    reranked: true,
    rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
    context_chunk_count: 2,
    context_token_count: 420,
    llm_provider: "gemini",
    llm_model: "gemini-2.5-flash",
    usage: {
      prompt_tokens: 500,
      completion_tokens: 90,
      total_tokens: 590,
    },
    retrieved_chunks: [
      {
        rank: 1,
        chunk_id: "chunk-1",
        document_id: "11111111-1111-1111-1111-111111111111",
        original_filename: "attention_paper.pdf",
        chunk_index: 2,
        content:
          "Multi-head attention allows the model to jointly attend to information from different representation subspaces.",
        token_count: 210,
        page_start: 3,
        page_end: 4,
        page_spans: [
          {
            document_page_id: "page-3",
            page_number: 3,
            char_start: 100,
            char_end: 420,
          },
        ],
        rrf_score: 0.0325,
        semantic_rank: 1,
        semantic_score: 0.915,
        bm25_rank: 1,
        bm25_score: 6.42,
        rerank_rank: 1,
        rerank_score: 8.11,
      },
      {
        rank: 2,
        chunk_id: "chunk-2",
        document_id: "22222222-2222-2222-2222-222222222222",
        original_filename: "wmt_results.pdf",
        chunk_index: 5,
        content: "The Transformer achieves 28.4 BLEU on WMT 2014 English-to-German.",
        token_count: 210,
        page_start: 8,
        page_end: 8,
        page_spans: [
          {
            document_page_id: "page-8",
            page_number: 8,
            char_start: 20,
            char_end: 210,
          },
        ],
        rrf_score: 0.0291,
        semantic_rank: 2,
        semantic_score: 0.872,
        bm25_rank: null,
        bm25_score: null,
        rerank_rank: 2,
        rerank_score: 6.84,
      },
    ],
    ...overrides,
  };
}

describe("ResearchChatPage", () => {
  afterEach(() => {
    vi.resetAllMocks();
  });

  it("shows empty/unindexed corpus guidance and clearly separates unavailable papers", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [
        makeDoc({
          id: "doc-unindexed",
          original_filename: "unindexed_preprint.pdf",
          status: "completed",
          is_indexed: false,
          chunk_count: 0,
        }),
      ],
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(
        screen.getByText(/none are indexed yet/i),
      ).toBeInTheDocument();
    });
    expect(
      screen.getByRole("link", { name: "Go to Document Library" }),
    ).toHaveAttribute("href", "/documents");

    await user.click(
      screen.getByRole("button", { name: /Scope: All indexed documents/i }),
    );
    expect(
      screen.getByLabelText("unindexed_preprint.pdf (unavailable for search)"),
    ).toBeDisabled();
  });

  it("sends corpus-wide request without document_ids, supports Enter/Shift+Enter, and navigates citations across turns", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 2,
      limit: 100,
      offset: 0,
      items: [
        makeDoc({
          id: "11111111-1111-1111-1111-111111111111",
          original_filename: "attention_paper.pdf",
        }),
        makeDoc({
          id: "22222222-2222-2222-2222-222222222222",
          original_filename: "wmt_results.pdf",
        }),
      ],
    });

    const firstResp = makeQAResponse();
    const secondResp = makeQAResponse({
      question: "What optimizer was used?",
      status: "partial",
      answer: "Adam optimizer was partially described [S1].",
      citations: [
        {
          source_label: "S1",
          document_id: "11111111-1111-1111-1111-111111111111",
          chunk_id: "chunk-opt",
          original_filename: "optimizer_notes.pdf",
          chunk_index: 1,
          page_start: 5,
          page_end: 5,
          page_numbers: [5],
          page_spans: [],
          quote: null,
        },
      ],
      retrieved_chunks: null,
    });

    vi.mocked(qaApi.askQuestion)
      .mockResolvedValueOnce(firstResp)
      .mockResolvedValueOnce(secondResp);

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    const composer = screen.getByLabelText("Ask a scientific research question");
    // Shift+Enter inserts newline without submitting
    await user.type(composer, "Line one{Shift>}{Enter}{/Shift}Line two");
    expect(qaApi.askQuestion).not.toHaveBeenCalled();
    expect((composer as HTMLTextAreaElement).value).toBe("Line one\nLine two");

    // Enter submits corpus-wide request (no document_ids field)
    await user.keyboard("{Enter}");

    await waitFor(() => {
      expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    });

    const firstCallPayload = vi.mocked(qaApi.askQuestion).mock.calls[0]?.[0];
    expect(firstCallPayload).toEqual({
      question: "Line one\nLine two",
      mode: "hybrid",
      top_k: 8,
      rerank: false,
      include_retrieved_chunks: true,
    });
    expect("document_ids" in (firstCallPayload ?? {})).toBe(false);

    // Click [S2] citation -> evidence panel highlights and focuses S2
    const s2Button = screen.getByRole("button", {
      name: "Inspect citation S2",
    });
    await user.click(s2Button);

    const evidencePanel = screen.getByRole("complementary", {
      name: "Source evidence panel",
    });
    const s2Card = within(evidencePanel).getByRole("article", {
      name: /Verified source S2: wmt_results\.pdf, p\. 8/i,
    });
    expect(s2Card).toHaveFocus();
    expect(
      within(s2Card).getByText(
        /The Transformer achieves 28\.4 BLEU on WMT 2014\./i,
      ),
    ).toBeInTheDocument();
    expect(within(s2Card).getByText("Rerank #2 · 6.840")).toBeInTheDocument();

    // Ask second question (partial answer with retrieved_chunks: null)
    await user.type(composer, "What optimizer was used?{Enter}");
    await waitFor(() => {
      expect(screen.getByText("Partial Evidence")).toBeInTheDocument();
    });
    expect(
      within(evidencePanel).getByText("optimizer_notes.pdf"),
    ).toBeInTheDocument();

    // Switch to Retrieved Passages tab -> gracefully handles retrieved_chunks: null
    await user.click(
      within(evidencePanel).getByRole("tab", { name: /Retrieved Passages/i }),
    );
    expect(
      within(evidencePanel).getByText(
        /Retrieved passage payloads were not included/i,
      ),
    ).toBeInTheDocument();

    // Clicking [S2] from the OLDER turn switches the Evidence Panel back to Turn 1's citations!
    await user.click(s2Button);
    await waitFor(() => {
      expect(
        within(evidencePanel).getByText("wmt_results.pdf"),
      ).toBeInTheDocument();
    });
  });

  it("supports document scoping, retrieval mode, rerank top_k clamping, and truncated-list disclosure", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 125,
      limit: 100,
      offset: 0,
      items: [
        makeDoc({
          id: "11111111-1111-1111-1111-111111111111",
          original_filename: "paper_one.pdf",
        }),
        makeDoc({
          id: "22222222-2222-2222-2222-222222222222",
          original_filename: "paper_two.pdf",
        }),
      ],
    });
    vi.mocked(qaApi.askQuestion).mockResolvedValueOnce(
      makeQAResponse({
        status: "insufficient_evidence",
        answer: "No relevant indexed research passages were found.",
        citations: [],
        retrieval_mode: "bm25",
        reranked: false,
        retrieved_chunks: [],
      }),
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    // Open document scope panel & check 100-doc truncation notice
    await user.click(
      screen.getByRole("button", { name: /Scope: All indexed documents/i }),
    );
    await waitFor(() => {
      expect(
        screen.getByText(/Showing the latest 2 of 125 uploaded documents/i),
      ).toBeInTheDocument();
    });

    // Select paper_one.pdf
    await user.click(screen.getByLabelText(/paper_one\.pdf/i));
    expect(
      screen.getByRole("button", { name: /Scope: 1 selected document/i }),
    ).toBeInTheDocument();

    // Set top_k to 30, then enable Rerank -> must clamp top_k to 20
    const topKInput = screen.getByLabelText("Top-K") as HTMLInputElement;
    await user.clear(topKInput);
    await user.type(topKInput, "30");
    expect(topKInput.value).toBe("30");

    await user.click(screen.getByLabelText("Rerank"));
    expect(topKInput.value).toBe("20");

    // Switch retrieval mode to BM25 and submit
    await user.click(screen.getByRole("button", { name: "BM25" }));
    await user.type(
      screen.getByLabelText("Ask a scientific research question"),
      "Does paper one measure perplexity?{Enter}",
    );

    await waitFor(() => {
      expect(
        screen.getByText(
          /The retrieved passages did not provide enough verified evidence/i,
        ),
      ).toBeInTheDocument();
    });

    expect(qaApi.askQuestion).toHaveBeenCalledWith(
      {
        question: "Does paper one measure perplexity?",
        mode: "bm25",
        top_k: 20,
        rerank: true,
        include_retrieved_chunks: true,
        document_ids: ["11111111-1111-1111-1111-111111111111"],
      },
      expect.any(AbortSignal),
    );
    expect(screen.queryByText("Grounded Answer")).not.toBeInTheDocument();
  });

  it("cancels an in-flight request, ignores late responses, and clears active sessions cleanly", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [makeDoc()],
    });

    let resolveLate!: (res: QAResponse) => void;
    let capturedSignal: AbortSignal | undefined;

    vi.mocked(qaApi.askQuestion)
      .mockImplementationOnce((_req, signal) => {
        capturedSignal = signal;
        return new Promise<QAResponse>((resolve) => {
          resolveLate = resolve;
        });
      })
      .mockImplementationOnce((_req, signal) => {
        capturedSignal = signal;
        return new Promise<QAResponse>(() => {});
      });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    const composer = screen.getByLabelText("Ask a scientific research question");
    await user.type(composer, "Explain layer normalization{Enter}");

    expect(
      screen.getByText(/Retrieving passages and generating grounded answer/i),
    ).toBeInTheDocument();

    // Cancel request
    await user.click(screen.getAllByRole("button", { name: "Cancel" })[0]!);
    expect(capturedSignal?.aborted).toBe(true);
    expect(
      screen.getByText("Request cancelled before a response arrived."),
    ).toBeInTheDocument();
    // Draft restored for easy editing
    expect((composer as HTMLTextAreaElement).value).toBe(
      "Explain layer normalization",
    );

    // Late resolution after cancel must NOT overwrite or display a grounded answer
    resolveLate(makeQAResponse());
    await waitFor(() => {
      expect(
        screen.getByText("Request cancelled before a response arrived."),
      ).toBeInTheDocument();
    });
    expect(screen.queryByText("Grounded Answer")).not.toBeInTheDocument();

    // Start a second request and click Clear Session while active -> aborts & clears turns
    await user.click(screen.getByRole("button", { name: "Ask Question" }));
    await user.click(screen.getByRole("button", { name: "Clear Session" }));

    expect(capturedSignal?.aborted).toBe(true);
    expect(
      screen.getByText("Ask a grounded research question"),
    ).toBeInTheDocument();
  });

  it("handles recoverable API errors and preserves question and settings on retry", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [makeDoc({ id: "11111111-1111-1111-1111-111111111111" })],
    });

    vi.mocked(qaApi.askQuestion)
      .mockRejectedValueOnce(
        new ApiError({
          status: 504,
          errorCode: "llm_timeout",
          detail:
            "Answer generation timed out while waiting for the language model.",
        }),
      )
      .mockResolvedValueOnce(makeQAResponse());

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    await user.click(screen.getByRole("button", { name: "Semantic" }));
    await user.type(
      screen.getByLabelText("Ask a scientific research question"),
      "What are the training hyperparameters?{Enter}",
    );

    await waitFor(() => {
      expect(
        screen.getByText(
          "Answer generation timed out while waiting for the language model.",
        ),
      ).toBeInTheDocument();
    });

    // Retry preserves original question and Semantic mode
    await user.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => {
      expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    });
    expect(qaApi.askQuestion).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        question: "What are the training hyperparameters?",
        mode: "semantic",
        include_retrieved_chunks: true,
      }),
      expect.any(AbortSignal),
    );
  });

  it("enforces Top-K bounds immediately for 0, negative, >50, >20 with rerank, empty blur, and valid edits", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [makeDoc()],
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    const topKInput = screen.getByLabelText("Top-K") as HTMLInputElement;
    expect(topKInput.value).toBe("8");

    // Temporarily clearing allows empty intermediate state, and blur restores valid value
    await user.clear(topKInput);
    expect(topKInput.value).toBe("");
    fireEvent.blur(topKInput);
    expect(topKInput.value).toBe("8");

    // Typing 0 immediately clamps visible input to 1
    await user.clear(topKInput);
    await user.type(topKInput, "0");
    expect(topKInput.value).toBe("1");

    // Negative input clamps immediately to 1 and never displays negative text
    fireEvent.change(topKInput, { target: { value: "-5" } });
    expect(topKInput.value).toBe("1");

    // Typing 500 immediately clamps visible input to 50 (never displays 500)
    await user.clear(topKInput);
    await user.type(topKInput, "500");
    expect(topKInput.value).toBe("50");

    // Valid intermediate typing (e.g. 12) works cleanly
    await user.clear(topKInput);
    await user.type(topKInput, "12");
    expect(topKInput.value).toBe("12");

    // With reranking enabled, values above 20 clamp immediately to 20
    await user.click(screen.getByLabelText("Rerank"));
    await user.clear(topKInput);
    await user.type(topKInput, "25");
    expect(topKInput.value).toBe("20");
  });

  it("opens, focuses, closes via Close/Escape, restores focus, and auto-closes mobile Evidence drawer on resize to desktop", async () => {
    const viewport = mockViewportMatchMedia(false);

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [makeDoc()],
    });
    vi.mocked(qaApi.askQuestion).mockResolvedValueOnce(makeQAResponse());

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    await user.type(
      screen.getByLabelText("Ask a scientific research question"),
      "How does multi-head attention work?{Enter}",
    );
    await waitFor(() => {
      expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    });

    // No modal dialog open yet on compact viewport
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();

    // Open mobile drawer using Evidence button -> focuses Close button with dialog semantics
    const evidenceTrigger = screen.getByRole("button", {
      name: /^Evidence \(2\)$/i,
    });
    await user.click(evidenceTrigger);

    const dialog = screen.getByRole("dialog", {
      name: "Source evidence drawer",
    });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    const closeBtn = within(dialog).getByRole("button", {
      name: "Close evidence panel",
    });
    expect(closeBtn).toHaveFocus();

    // Close via Close button -> restores focus to trigger
    await user.click(closeBtn);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(evidenceTrigger).toHaveFocus();

    // Re-open and close via Escape -> restores focus to trigger
    await user.click(evidenceTrigger);
    expect(
      screen.getByRole("dialog", { name: "Source evidence drawer" }),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(evidenceTrigger).toHaveFocus();

    // Re-open then resize viewport to desktop -> auto-closes modal drawer cleanly
    await user.click(evidenceTrigger);
    expect(
      screen.getByRole("dialog", { name: "Source evidence drawer" }),
    ).toBeInTheDocument();

    act(() => {
      viewport.setDesktop(true);
    });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Close evidence panel" }),
    ).not.toBeInTheDocument();

    viewport.spy.mockRestore();
  });

  it("does not activate mobile drawer semantics when selecting citations on desktop", async () => {
    const viewport = mockViewportMatchMedia(true);

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [makeDoc()],
    });
    vi.mocked(qaApi.askQuestion).mockResolvedValueOnce(makeQAResponse());

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    await user.type(
      screen.getByLabelText("Ask a scientific research question"),
      "How does multi-head attention work?{Enter}",
    );
    await waitFor(() => {
      expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "Inspect citation S2" }));

    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Close evidence panel" }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("article", {
        name: /Verified source S2: wmt_results\.pdf, p\. 8/i,
      }),
    ).toHaveFocus();

    viewport.spy.mockRestore();
  });

  it("preserves original document_ids, mode, rerank, and top_k on Retry even after controls change", async () => {
    const docId = "11111111-1111-1111-1111-111111111111";
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 1,
      limit: 100,
      offset: 0,
      items: [makeDoc({ id: docId, original_filename: "scoped_paper.pdf" })],
    });

    vi.mocked(qaApi.askQuestion)
      .mockRejectedValueOnce(
        new ApiError({
          status: 429,
          errorCode: "llm_rate_limited",
          detail: "Answer generation is temporarily rate-limited.",
        }),
      )
      .mockResolvedValueOnce(makeQAResponse());

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchChatPage />
      </MemoryRouter>,
    );

    // Configure specific settings: scoped doc + BM25 + rerank + top_k=12
    await user.click(
      screen.getByRole("button", { name: /Scope: All indexed documents/i }),
    );
    await user.click(await screen.findByLabelText(/scoped_paper\.pdf/i));
    await user.click(screen.getByRole("button", { name: "BM25" }));
    await user.click(screen.getByLabelText("Rerank"));
    const topKInput = screen.getByLabelText("Top-K") as HTMLInputElement;
    await user.clear(topKInput);
    await user.type(topKInput, "12");

    await user.type(
      screen.getByLabelText("Ask a scientific research question"),
      "Summarize the ablation table{Enter}",
    );

    await waitFor(() => {
      expect(
        screen.getByText("Answer generation is temporarily rate-limited."),
      ).toBeInTheDocument();
    });

    // Mutate all top controls before clicking Retry
    await user.click(
      screen.getByRole("button", { name: "Reset to corpus-wide" }),
    );
    await user.click(screen.getByRole("button", { name: "Hybrid" }));
    await user.click(screen.getByLabelText("Rerank"));
    await user.clear(topKInput);
    await user.type(topKInput, "5");

    // Click Retry -> must resend the ORIGINAL scoped settings
    await user.click(screen.getByRole("button", { name: "Retry" }));

    await waitFor(() => {
      expect(screen.getByText("Grounded Answer")).toBeInTheDocument();
    });

    expect(qaApi.askQuestion).toHaveBeenNthCalledWith(
      2,
      {
        question: "Summarize the ablation table",
        mode: "bm25",
        top_k: 12,
        rerank: true,
        include_retrieved_chunks: true,
        document_ids: [docId],
      },
      expect.any(AbortSignal),
    );
  });

  it("enforces the 100-document selection cap in ResearchControls", async () => {
    const docs = Array.from({ length: 101 }, (_, idx) =>
      makeDoc({
        id: `doc-${idx + 1}`,
        original_filename: `paper_${idx + 1}.pdf`,
      }),
    );
    const selected100 = docs.slice(0, 100).map((d) => d.id);
    const onChangeSelected = vi.fn();

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <ResearchControls
          documents={docs}
          totalDocuments={101}
          isLoadingDocuments={false}
          documentsError={null}
          onRetryDocuments={vi.fn()}
          selectedDocumentIds={selected100}
          onChangeSelectedDocumentIds={onChangeSelected}
          mode="hybrid"
          onChangeMode={vi.fn()}
          rerank={false}
          onChangeRerank={vi.fn()}
          topK={8}
          onChangeTopK={vi.fn()}
        />
      </MemoryRouter>,
    );

    await user.click(
      screen.getByRole("button", { name: /Scope: 100 selected documents/i }),
    );

    expect(
      screen.getByText(/Maximum of 100 documents selected/i),
    ).toBeInTheDocument();

    const doc101Checkbox = screen.getByLabelText(/paper_101\.pdf/i);
    expect(doc101Checkbox).toBeDisabled();
    await user.click(doc101Checkbox);
    expect(onChangeSelected).not.toHaveBeenCalled();
  });
});
