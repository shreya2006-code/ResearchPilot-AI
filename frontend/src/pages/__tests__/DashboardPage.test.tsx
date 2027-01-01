import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import * as documentsApi from "../../api/documents";
import * as healthApi from "../../api/health";
import type { DocumentDetailResponse } from "../../types/api";
import { DashboardPage } from "../DashboardPage";

vi.mock("../../api/documents");
vi.mock("../../api/health");

function makeDoc(
  overrides: Partial<DocumentDetailResponse> = {},
): DocumentDetailResponse {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    original_filename: "attention_is_all_you_need.pdf",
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
    total_tokens: 7800,
    embedding_model: "BAAI/bge-small-en-v1.5",
    ...overrides,
  };
}

describe("DashboardPage", () => {
  afterEach(() => {
    vi.resetAllMocks();
  });

  it("derives corpus metrics from real API responses and renders recent documents", async () => {
    vi.mocked(healthApi.getSystemHealth).mockResolvedValue({
      api: { status: "ok", service: "ResearchPilot AI", version: "0.1.0" },
      apiError: null,
      database: { status: "ok", database: "connected" },
      databaseError: null,
    });

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 4,
      limit: 100,
      offset: 0,
      items: [
        makeDoc({
          id: "doc-1",
          original_filename: "transformers_2017.pdf",
          status: "completed",
          is_indexed: true,
          page_count: 15,
        }),
        makeDoc({
          id: "doc-2",
          original_filename: "rag_survey_2025.pdf",
          status: "completed",
          is_indexed: false,
          chunk_count: 0,
          total_tokens: 0,
          embedding_model: null,
          page_count: 22,
        }),
        makeDoc({
          id: "doc-3",
          original_filename: "pending_preprint.pdf",
          status: "processing",
          is_indexed: false,
          chunk_count: 0,
          total_tokens: 0,
          embedding_model: null,
          page_count: null,
        }),
        makeDoc({
          id: "doc-4",
          original_filename: "corrupted_scan.pdf",
          status: "failed",
          is_indexed: false,
          chunk_count: 0,
          total_tokens: 0,
          embedding_model: null,
          page_count: null,
          error_message: "PDF contains no extractable text.",
        }),
      ],
    });

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("transformers_2017.pdf")).toBeInTheDocument();
    });

    // System status
    const statusSection = screen.getByRole("region", { name: "System Status" });
    expect(within(statusSection).getAllByText("Connected")).toHaveLength(2);
    expect(
      within(statusSection).getByText("ResearchPilot AI v0.1.0"),
    ).toBeInTheDocument();

    // Corpus overview metrics: 4 total, 1 indexed, 1 pending/processing, 1 failed, 37 pages
    const corpusSection = screen.getByRole("region", {
      name: "Research Corpus Overview",
    });
    expect(within(corpusSection).getByText("4")).toBeInTheDocument();
    expect(within(corpusSection).getByText("37")).toBeInTheDocument();
    expect(
      within(corpusSection).getByText("Across 2 extracted PDFs"),
    ).toBeInTheDocument();

    // Recent documents & library navigation
    expect(screen.getByText("rag_survey_2025.pdf")).toBeInTheDocument();
    expect(screen.getByText("corrupted_scan.pdf")).toBeInTheDocument();
    expect(
      screen.getByRole("link", { name: /View all/i }),
    ).toHaveAttribute("href", "/documents");
  });

  it("displays loading state and handles API and database failures gracefully", async () => {
    vi.mocked(healthApi.getSystemHealth).mockResolvedValue({
      api: null,
      apiError: "Unable to connect to the ResearchPilot API server.",
      database: null,
      databaseError: "PostgreSQL database is unavailable.",
    });

    vi.mocked(documentsApi.listDocuments).mockRejectedValueOnce(
      new ApiError({
        status: 500,
        errorCode: "document_list_failed",
        detail: "Failed to list documents.",
      }),
    );

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Unable to load corpus overview"),
      ).toBeInTheDocument();
    });

    expect(screen.getByText("Failed to list documents.")).toBeInTheDocument();
    const statusSection = screen.getByRole("region", { name: "System Status" });
    expect(within(statusSection).getAllByText("Unavailable")).toHaveLength(2);
  });

  it("supports quick upload, surfaces HTTP 201 auto-indexing failure separately, and allows manual retry", async () => {
    vi.mocked(healthApi.getSystemHealth).mockResolvedValue({
      api: { status: "ok", service: "ResearchPilot AI", version: "0.1.0" },
      apiError: null,
      database: { status: "ok", database: "connected" },
      databaseError: null,
    });

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 0,
      limit: 100,
      offset: 0,
      items: [],
    });

    vi.mocked(documentsApi.uploadDocument).mockResolvedValueOnce({
      id: "doc-partial-1",
      original_filename: "diffusion_paper.pdf",
      status: "completed",
      page_count: 12,
      file_size_bytes: 4096,
      content_type: "application/pdf",
      sha256_hash: "b".repeat(64),
      created_at: "2027-01-01T12:00:00Z",
      is_indexed: false,
      indexing_status: "failed",
      chunk_count: 0,
      total_tokens: 0,
      embedding_model: null,
      indexing_error:
        "Document was uploaded and extracted, but automatic indexing failed.",
    });

    vi.mocked(documentsApi.indexDocument).mockResolvedValueOnce({
      document_id: "doc-partial-1",
      status: "indexed",
      chunk_count: 18,
      total_tokens: 5400,
      embedding_model: "BAAI/bge-small-en-v1.5",
      embedding_dimension: 384,
      reindexed: false,
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(
        screen.getByText("No research papers uploaded yet"),
      ).toBeInTheDocument();
    });

    const fileInput = screen.getByLabelText(/Select a PDF file/i);
    const pdfFile = new File(["%PDF-1.4 content"], "diffusion_paper.pdf", {
      type: "application/pdf",
    });

    await user.upload(fileInput, pdfFile);
    await user.click(
      screen.getByLabelText(/Automatically index into pgvector after upload/i),
    );
    await user.click(screen.getByRole("button", { name: /Upload PDF/i }));

    await waitFor(() => {
      const alert = screen.getByRole("alert");
      expect(
        within(alert).getByText(
          "Document was uploaded and extracted, but automatic indexing failed.",
        ),
      ).toBeInTheDocument();
      expect(
        within(alert).getByRole("button", { name: /Retry Indexing/i }),
      ).toBeInTheDocument();
    });

    expect(documentsApi.uploadDocument).toHaveBeenCalledWith(
      pdfFile,
      expect.objectContaining({ autoIndex: true }),
    );

    // Retry indexing directly from the partial-success warning banner
    await user.click(screen.getByRole("button", { name: /Retry Indexing/i }));

    await waitFor(() => {
      expect(screen.getByText(/Uploaded and indexed/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/18 chunks/i)).toBeInTheDocument();
    expect(documentsApi.indexDocument).toHaveBeenCalledWith(
      "doc-partial-1",
      expect.objectContaining({ forceReindex: false }),
    );
  });

  it("rejects non-PDF files client-side before invoking upload API", async () => {
    vi.mocked(healthApi.getSystemHealth).mockResolvedValue({
      api: { status: "ok", service: "ResearchPilot AI", version: "0.1.0" },
      apiError: null,
      database: { status: "ok", database: "connected" },
      databaseError: null,
    });
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 0,
      limit: 100,
      offset: 0,
      items: [],
    });

    const user = userEvent.setup({ applyAccept: false });
    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("Quick PDF Upload")).toBeInTheDocument();
    });

    const fileInput = screen.getByLabelText(/Select a PDF file/i);
    const badFile = new File(["plain text"], "notes.txt", {
      type: "text/plain",
    });

    await user.upload(fileInput, badFile);

    expect(
      screen.getByText(/Only PDF files with a \.pdf extension are supported/i),
    ).toBeInTheDocument();
    expect(documentsApi.uploadDocument).not.toHaveBeenCalled();
  });

  it("displays an explicit partial-sample notice when corpus total exceeds loaded items", async () => {
    vi.mocked(healthApi.getSystemHealth).mockResolvedValue({
      api: { status: "ok", service: "ResearchPilot AI", version: "0.1.0" },
      apiError: null,
      database: { status: "ok", database: "connected" },
      databaseError: null,
    });

    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      total: 145,
      limit: 100,
      offset: 0,
      items: [
        makeDoc({ id: "doc-1", original_filename: "latest_1.pdf", page_count: 10 }),
        makeDoc({ id: "doc-2", original_filename: "latest_2.pdf", page_count: 12 }),
      ],
    });

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("145")).toBeInTheDocument();
    });

    expect(
      screen.getByText(
        /Status breakdown and page totals reflect the latest 2 of 145 documents\./i,
      ),
    ).toBeInTheDocument();
  });
});
