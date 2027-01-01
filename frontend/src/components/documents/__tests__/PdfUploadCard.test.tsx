import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import * as documentsApi from "../../../api/documents";
import type {
  DocumentIndexResponse,
  DocumentUploadResponse,
} from "../../../types/api";
import { validatePdfFile } from "../../../utils/format";
import { PdfUploadCard } from "../PdfUploadCard";

vi.mock("../../../api/documents");

function makeUploadResponse(
  overrides: Partial<DocumentUploadResponse> = {},
): DocumentUploadResponse {
  return {
    id: "doc-a",
    original_filename: "paper_a.pdf",
    status: "completed",
    page_count: 10,
    file_size_bytes: 2048,
    content_type: "application/pdf",
    sha256_hash: "a".repeat(64),
    created_at: "2027-01-01T10:00:00Z",
    is_indexed: false,
    indexing_status: "failed",
    chunk_count: 0,
    total_tokens: 0,
    embedding_model: null,
    indexing_error: "Automatic indexing failed.",
    ...overrides,
  };
}

describe("PdfUploadCard & validatePdfFile regression tests", () => {
  afterEach(() => {
    vi.resetAllMocks();
  });

  it("rejects empty-stem (.pdf) and control-character filenames", () => {
    const emptyStem = new File(["%PDF-1.4"], ".pdf", {
      type: "application/pdf",
    });
    const dotStem = new File(["%PDF-1.4"], "..pdf", {
      type: "application/pdf",
    });
    const controlChar = new File(["%PDF-1.4"], "paper\u0007name.pdf", {
      type: "application/pdf",
    });
    const valid = new File(["%PDF-1.4"], "valid_paper.pdf", {
      type: "application/pdf",
    });

    expect(validatePdfFile(emptyStem)).toMatch(/valid filename/i);
    expect(validatePdfFile(dotStem)).toMatch(/traversal|valid filename/i);
    expect(validatePdfFile(controlChar)).toMatch(/control characters/i);
    expect(validatePdfFile(valid)).toBeNull();
  });

  it("resets the file input value after validation failure so re-selecting works", async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<PdfUploadCard />);

    const fileInput = screen.getByLabelText(
      /Select a PDF file/i,
    ) as HTMLInputElement;
    const badFile = new File(["oops"], ".pdf", { type: "application/pdf" });

    await user.upload(fileInput, badFile);
    expect(screen.getByRole("alert")).toBeInTheDocument();
    expect(fileInput.value).toBe("");

    const goodFile = new File(["%PDF-1.4 ok"], "corrected.pdf", {
      type: "application/pdf",
    });
    await user.upload(fileInput, goodFile);
    expect(screen.getByText("corrected.pdf")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: /Upload PDF/i }),
    ).not.toBeDisabled();
  });

  it("keeps upload and retry-indexing controllers independent and resets loading states cleanly", async () => {
    let resolveIndex!: (val: DocumentIndexResponse) => void;
    let indexSignal: AbortSignal | undefined;

    vi.mocked(documentsApi.uploadDocument)
      .mockResolvedValueOnce(
        makeUploadResponse({
          id: "doc-a",
          original_filename: "paper_a.pdf",
          indexing_status: "failed",
        }),
      )
      .mockResolvedValueOnce(
        makeUploadResponse({
          id: "doc-b",
          original_filename: "paper_b.pdf",
          indexing_status: "skipped",
          indexing_error: null,
        }),
      );

    vi.mocked(documentsApi.indexDocument).mockImplementationOnce(
      (_id, options) => {
        indexSignal = options?.signal;
        return new Promise<DocumentIndexResponse>((resolve) => {
          resolveIndex = resolve;
        });
      },
    );

    const onIndexComplete = vi.fn();
    const user = userEvent.setup();
    render(<PdfUploadCard onIndexComplete={onIndexComplete} />);

    // 1. Upload Paper A -> HTTP 201 with automatic indexing failed
    const fileA = new File(["%PDF-1.4 A"], "paper_a.pdf", {
      type: "application/pdf",
    });
    await user.upload(screen.getByLabelText(/Select a PDF file/i), fileA);
    await user.click(screen.getByRole("button", { name: /Upload PDF/i }));

    const retryBtn = await screen.findByRole("button", {
      name: /Retry Indexing/i,
    });
    await user.click(retryBtn);
    expect(
      screen.getByRole("button", { name: /Retrying…/i }),
    ).toBeDisabled();

    // 2. While Paper A's retry indexing is still in flight, upload Paper B
    const fileB = new File(["%PDF-1.4 B"], "paper_b.pdf", {
      type: "application/pdf",
    });
    await user.upload(screen.getByLabelText(/Select a PDF file/i), fileB);
    await user.click(screen.getByRole("button", { name: /Upload PDF/i }));

    // Paper A's indexing request must NOT have been aborted by Paper B's upload
    expect(indexSignal?.aborted).toBe(false);

    await waitFor(() => {
      expect(screen.getByText("paper_b.pdf")).toBeInTheDocument();
    });

    // 3. Resolve Paper A's indexing -> must notify parent AND reset isRetryingIndex
    //    so Paper B's "Index Now" button is enabled (not stuck spinning)
    resolveIndex({
      document_id: "doc-a",
      status: "indexed",
      chunk_count: 8,
      total_tokens: 2400,
      embedding_model: "BAAI/bge-small-en-v1.5",
      embedding_dimension: 384,
      reindexed: false,
    });

    await waitFor(() => {
      expect(onIndexComplete).toHaveBeenCalledTimes(1);
    });

    const indexNowBtn = screen.getByRole("button", { name: "Index Now" });
    expect(indexNowBtn).not.toBeDisabled();
  });
});
