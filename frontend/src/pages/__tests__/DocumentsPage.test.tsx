import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import * as documentsApi from "../../api/documents";
import { DocumentDetailDrawer } from "../../components/documents/DocumentDetailDrawer";
import type {
  DocumentDeleteResponse,
  DocumentDetailResponse,
  DocumentIndexResponse,
  DocumentListResponse,
} from "../../types/api";
import { DocumentsPage } from "../DocumentsPage";

vi.mock("../../api/documents");

function makeDoc(
  overrides: Partial<DocumentDetailResponse> = {},
): DocumentDetailResponse {
  return {
    id: "11111111-1111-1111-1111-111111111111",
    original_filename: "bert_pretraining.pdf",
    status: "completed",
    page_count: 16,
    file_size_bytes: 512000,
    content_type: "application/pdf",
    sha256_hash: "c".repeat(64),
    error_message: null,
    created_at: "2027-01-01T09:00:00Z",
    updated_at: "2027-01-01T09:05:00Z",
    is_indexed: false,
    chunk_count: 0,
    total_tokens: 0,
    embedding_model: null,
    ...overrides,
  };
}

describe("DocumentsPage", () => {
  afterEach(() => {
    vi.resetAllMocks();
  });

  it("renders empty state when the document library has no documents", async () => {
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [],
      total: 0,
      limit: 20,
      offset: 0,
    });

    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(
        screen.getByText("Your document library is empty"),
      ).toBeInTheDocument();
    });
    expect(screen.getByText(/Showing 0–0 of 0 documents/i)).toBeInTheDocument();
  });

  it("supports pagination controls and clearly labelled local page filtering", async () => {
    const page1Docs = [
      makeDoc({
        id: "doc-1",
        original_filename: "alpha_retrieval.pdf",
        is_indexed: true,
        chunk_count: 12,
      }),
      makeDoc({
        id: "doc-2",
        original_filename: "beta_embeddings.pdf",
        is_indexed: false,
      }),
    ];
    const page2Docs = [
      makeDoc({
        id: "doc-3",
        original_filename: "gamma_reranking.pdf",
        is_indexed: true,
        chunk_count: 8,
      }),
    ];

    vi.mocked(documentsApi.listDocuments).mockImplementation(
      async ({ offset = 0, limit = 20 } = {}) => {
        if (offset === 0) {
          return { items: page1Docs, total: 21, limit, offset: 0 };
        }
        return { items: page2Docs, total: 21, limit, offset };
      },
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("alpha_retrieval.pdf")).toBeInTheDocument();
    });

    expect(
      screen.getByText(/Local filter applies only to the 2 documents loaded/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/Page 1 of 2/i)).toBeInTheDocument();

    // Local filename filter
    await user.type(
      screen.getByLabelText("Filter loaded page by filename"),
      "alpha",
    );
    expect(screen.getByText("alpha_retrieval.pdf")).toBeInTheDocument();
    expect(screen.queryByText("beta_embeddings.pdf")).not.toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: "Clear local filters" }),
    );
    expect(screen.getByText("beta_embeddings.pdf")).toBeInTheDocument();

    // Paginate to page 2
    await user.click(screen.getByRole("button", { name: /Next/i }));

    await waitFor(() => {
      expect(screen.getByText("gamma_reranking.pdf")).toBeInTheDocument();
    });
    expect(documentsApi.listDocuments).toHaveBeenLastCalledWith(
      expect.objectContaining({ limit: 20, offset: 20 }),
    );
    expect(screen.getByText(/Page 2 of 2/i)).toBeInTheDocument();
  });

  it("handles manual indexing failure, retry success, and detail drawer inspection", async () => {
    const unindexedDoc = makeDoc({
      id: "doc-idx-1",
      original_filename: "graph_neural_nets.pdf",
      is_indexed: false,
      chunk_count: 0,
      total_tokens: 0,
      embedding_model: null,
    });
    const indexedDoc = makeDoc({
      id: "doc-idx-1",
      original_filename: "graph_neural_nets.pdf",
      is_indexed: true,
      chunk_count: 14,
      total_tokens: 4200,
      embedding_model: "BAAI/bge-small-en-v1.5",
    });

    let currentDoc = unindexedDoc;
    vi.mocked(documentsApi.listDocuments).mockImplementation(async () => ({
      items: [currentDoc],
      total: 1,
      limit: 20,
      offset: 0,
    }));
    vi.mocked(documentsApi.getDocument).mockImplementation(
      async () => currentDoc,
    );

    vi.mocked(documentsApi.indexDocument)
      .mockRejectedValueOnce(
        new ApiError({
          status: 500,
          errorCode: "indexing_failed",
          detail: "Failed to index document chunks and embeddings.",
        }),
      )
      .mockImplementationOnce(async () => {
        currentDoc = indexedDoc;
        return {
          document_id: "doc-idx-1",
          status: "indexed",
          chunk_count: 14,
          total_tokens: 4200,
          embedding_model: "BAAI/bge-small-en-v1.5",
          embedding_dimension: 384,
          reindexed: false,
        };
      });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("graph_neural_nets.pdf")).toBeInTheDocument();
    });

    // First manual index attempt fails -> sanitized error displayed
    await user.click(
      screen.getByRole("button", { name: "Index graph_neural_nets.pdf" }),
    );
    await waitFor(() => {
      expect(
        screen.getByText(
          /Indexing failed for "graph_neural_nets\.pdf": Failed to index document chunks and embeddings\./i,
        ),
      ).toBeInTheDocument();
    });

    // Retry indexing succeeds
    await user.click(
      screen.getByRole("button", { name: "Index graph_neural_nets.pdf" }),
    );
    await waitFor(() => {
      expect(
        screen.getByText(/Indexed "graph_neural_nets\.pdf" \(14 chunks/i),
      ).toBeInTheDocument();
    });

    // Open detail drawer and verify fetched metadata
    await user.click(
      screen.getByRole("button", {
        name: "View details for graph_neural_nets.pdf",
      }),
    );

    const dialog = await screen.findByRole("dialog");
    await waitFor(() => {
      expect(
        within(dialog).getByText("BAAI/bge-small-en-v1.5"),
      ).toBeInTheDocument();
    });
    expect(within(dialog).getByText("4,200")).toBeInTheDocument();
    expect(
      within(dialog).getByRole("button", { name: /Force Reindex/i }),
    ).toBeInTheDocument();

    // Close drawer
    await user.click(
      within(dialog).getByRole("button", { name: "Close document details" }),
    );
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("requires confirmation before deleting a document and updates list after deletion", async () => {
    const doc = makeDoc({
      id: "doc-del-1",
      original_filename: "obsolete_draft.pdf",
      is_indexed: true,
      chunk_count: 5,
    });

    let items: DocumentDetailResponse[] = [doc];
    vi.mocked(documentsApi.listDocuments).mockImplementation(async () => ({
      items,
      total: items.length,
      limit: 20,
      offset: 0,
    }));

    vi.mocked(documentsApi.deleteDocument).mockImplementation(async () => {
      items = [];
      return {
        document_id: "doc-del-1",
        original_filename: "obsolete_draft.pdf",
        status: "deleted",
      };
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("obsolete_draft.pdf")).toBeInTheDocument();
    });

    // Open delete confirmation dialog and cancel first
    await user.click(
      screen.getByRole("button", { name: "Delete obsolete_draft.pdf" }),
    );
    const confirmDialog = screen.getByRole("dialog");
    expect(
      within(confirmDialog).getByText("Delete document permanently?"),
    ).toBeInTheDocument();
    await user.click(within(confirmDialog).getByRole("button", { name: "Cancel" }));
    expect(documentsApi.deleteDocument).not.toHaveBeenCalled();

    // Open again and confirm deletion
    await user.click(
      screen.getByRole("button", { name: "Delete obsolete_draft.pdf" }),
    );
    const dialog2 = screen.getByRole("dialog");
    await user.click(
      within(dialog2).getByRole("button", { name: "Delete Document" }),
    );

    await waitFor(() => {
      expect(
        screen.getByText(/Deleted "obsolete_draft\.pdf"/i),
      ).toBeInTheDocument();
    });
    expect(documentsApi.deleteDocument).toHaveBeenCalledWith("doc-del-1");
    expect(
      screen.getByText("Your document library is empty"),
    ).toBeInTheDocument();
  });

  it("handles list API errors and upload duplicate errors cleanly", async () => {
    vi.mocked(documentsApi.listDocuments)
      .mockRejectedValueOnce(
        new ApiError({
          status: 500,
          errorCode: "document_list_failed",
          detail: "Failed to list documents.",
        }),
      )
      .mockResolvedValueOnce({
        items: [],
        total: 0,
        limit: 20,
        offset: 0,
      });

    vi.mocked(documentsApi.uploadDocument).mockRejectedValueOnce(
      new ApiError({
        status: 409,
        errorCode: "duplicate_document",
        detail: "A document with identical content already exists.",
        documentId: "existing-doc-id",
      }),
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("Unable to load documents")).toBeInTheDocument();
    });
    expect(screen.getByText("Failed to list documents.")).toBeInTheDocument();

    // Retry loading documents succeeds
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => {
      expect(
        screen.getByText("Your document library is empty"),
      ).toBeInTheDocument();
    });

    // Duplicate upload surfaces 409 error cleanly
    const pdfFile = new File(["%PDF-1.4 dup"], "duplicate.pdf", {
      type: "application/pdf",
    });
    await user.upload(screen.getByLabelText(/Select a PDF file/i), pdfFile);
    await user.click(screen.getByRole("button", { name: /Upload PDF/i }));

    await waitFor(() => {
      expect(
        screen.getByText("Duplicate document detected"),
      ).toBeInTheDocument();
    });
    expect(
      screen.getByText("A document with identical content already exists."),
    ).toBeInTheDocument();
  });

  it("refreshes the active page rather than a stale page when indexing completes after paginating", async () => {
    let resolveIndex!: (res: DocumentIndexResponse) => void;
    const page1Doc = makeDoc({
      id: "doc-p1",
      original_filename: "page1_paper.pdf",
      is_indexed: false,
    });
    const page2Doc = makeDoc({
      id: "doc-p2",
      original_filename: "page2_paper.pdf",
      is_indexed: true,
      chunk_count: 9,
    });

    vi.mocked(documentsApi.listDocuments).mockImplementation(
      async ({ offset = 0, limit = 20 } = {}) => {
        if (offset === 0) {
          return { items: [page1Doc], total: 21, limit, offset: 0 };
        }
        return { items: [page2Doc], total: 21, limit, offset };
      },
    );

    vi.mocked(documentsApi.indexDocument).mockImplementationOnce(
      () =>
        new Promise<DocumentIndexResponse>((resolve) => {
          resolveIndex = resolve;
        }),
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("page1_paper.pdf")).toBeInTheDocument();
    });

    // Start indexing on page 1
    await user.click(
      screen.getByRole("button", { name: "Index page1_paper.pdf" }),
    );

    // Navigate to page 2 while indexing is still pending
    await user.click(screen.getByRole("button", { name: /Next/i }));
    await waitFor(() => {
      expect(screen.getByText("page2_paper.pdf")).toBeInTheDocument();
    });

    // Resolve indexing -> must reload offset 20 (page 2), NOT offset 0 (page 1)
    resolveIndex({
      document_id: "doc-p1",
      status: "indexed",
      chunk_count: 10,
      total_tokens: 3000,
      embedding_model: "BAAI/bge-small-en-v1.5",
      embedding_dimension: 384,
      reindexed: false,
    });

    await waitFor(() => {
      expect(
        screen.getByText(/Indexed "page1_paper\.pdf"/i),
      ).toBeInTheDocument();
    });

    expect(documentsApi.listDocuments).toHaveBeenLastCalledWith(
      expect.objectContaining({ limit: 20, offset: 20 }),
    );
    expect(screen.getByText("page2_paper.pdf")).toBeInTheDocument();
    expect(screen.queryByText("page1_paper.pdf")).not.toBeInTheDocument();
  });

  it("ignores out-of-order stale pagination responses", async () => {
    let resolvePage1!: (res: DocumentListResponse) => void;
    let resolvePage2!: (res: DocumentListResponse) => void;
    let callCount = 0;

    vi.mocked(documentsApi.listDocuments).mockImplementation(
      ({ offset = 0, limit = 20 } = {}) => {
        callCount += 1;
        if (callCount === 1) {
          return Promise.resolve({
            items: [makeDoc({ id: "doc-init", original_filename: "initial.pdf" })],
            total: 40,
            limit,
            offset: 0,
          });
        }
        if (offset === 20 && callCount === 2) {
          return new Promise<DocumentListResponse>((resolve) => {
            resolvePage1 = resolve;
          });
        }
        return new Promise<DocumentListResponse>((resolve) => {
          resolvePage2 = resolve;
        });
      },
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("initial.pdf")).toBeInTheDocument();
    });

    // Go to page 2 (pending), then change page size to 10 (triggers offset 0 request)
    await user.click(screen.getByRole("button", { name: /Next/i }));
    await user.selectOptions(
      screen.getByLabelText("Documents per page"),
      "10",
    );

    // Newer request resolves first
    resolvePage2({
      items: [makeDoc({ id: "doc-newer", original_filename: "newer_page.pdf" })],
      total: 40,
      limit: 10,
      offset: 0,
    });

    await waitFor(() => {
      expect(screen.getByText("newer_page.pdf")).toBeInTheDocument();
    });

    // Older out-of-order request resolves later -> must NOT overwrite newer_page.pdf
    resolvePage1({
      items: [makeDoc({ id: "doc-stale", original_filename: "stale_page.pdf" })],
      total: 40,
      limit: 20,
      offset: 20,
    });

    await waitFor(() => {
      expect(screen.getByText("newer_page.pdf")).toBeInTheDocument();
    });
    expect(screen.queryByText("stale_page.pdf")).not.toBeInTheDocument();
  });

  it("isolates Escape in nested ConfirmDialog, blocks Escape while deleting, and manages focus", async () => {
    const doc = makeDoc({
      id: "doc-nested",
      original_filename: "nested_focus.pdf",
      is_indexed: true,
      chunk_count: 4,
    });

    let resolveDelete!: (res: DocumentDeleteResponse) => void;
    vi.mocked(documentsApi.listDocuments).mockResolvedValue({
      items: [doc],
      total: 1,
      limit: 20,
      offset: 0,
    });
    vi.mocked(documentsApi.getDocument).mockResolvedValue(doc);
    vi.mocked(documentsApi.deleteDocument).mockImplementationOnce(
      () =>
        new Promise<DocumentDeleteResponse>((resolve) => {
          resolveDelete = resolve;
        }),
    );

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    const detailsBtn = await screen.findByRole("button", {
      name: "View details for nested_focus.pdf",
    });
    await user.click(detailsBtn);

    // Drawer opens and focuses its Close button
    const closeDrawerBtn = await screen.findByRole("button", {
      name: "Close document details",
    });
    expect(closeDrawerBtn).toHaveFocus();

    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Delete Document" }),
      ).toBeInTheDocument();
    });

    // Open ConfirmDialog from inside the drawer -> focuses Cancel button
    const drawerDeleteBtn = screen.getByRole("button", {
      name: "Delete Document",
    });
    await user.click(drawerDeleteBtn);

    const cancelBtn = screen.getByRole("button", { name: "Cancel" });
    expect(cancelBtn).toHaveFocus();

    // Pressing Escape closes ONLY ConfirmDialog, keeping the drawer open and restoring focus
    await user.keyboard("{Escape}");
    expect(
      screen.queryByText("Delete document permanently?"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Close document details" }),
    ).toBeInTheDocument();
    expect(drawerDeleteBtn).toHaveFocus();

    // Re-open ConfirmDialog and start deletion -> Escape must dismiss NEITHER dialog
    await user.click(drawerDeleteBtn);
    const dialogs = screen.getAllByRole("dialog");
    const confirmDialog = dialogs[dialogs.length - 1]!;
    await user.click(
      within(confirmDialog).getByRole("button", { name: "Delete Document" }),
    );

    await user.keyboard("{Escape}");
    expect(
      screen.getByText("Delete document permanently?"),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Close document details" }),
    ).toBeInTheDocument();

    // Resolve deletion -> closes both cleanly
    resolveDelete({
      document_id: "doc-nested",
      original_filename: "nested_focus.pdf",
      status: "deleted",
    });

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
  });

  it("steps back to the previous page when deleting the last remaining item on page 2", async () => {
    const page1Doc = makeDoc({
      id: "doc-p1",
      original_filename: "first_page_doc.pdf",
    });
    const page2Doc = makeDoc({
      id: "doc-p2-last",
      original_filename: "last_item_page2.pdf",
    });

    let page2Deleted = false;
    vi.mocked(documentsApi.listDocuments).mockImplementation(
      async ({ offset = 0, limit = 20 } = {}) => {
        if (offset === 0) {
          return {
            items: [page1Doc],
            total: page2Deleted ? 20 : 21,
            limit,
            offset: 0,
          };
        }
        return {
          items: page2Deleted ? [] : [page2Doc],
          total: page2Deleted ? 20 : 21,
          limit,
          offset,
        };
      },
    );

    vi.mocked(documentsApi.deleteDocument).mockImplementationOnce(async () => {
      page2Deleted = true;
      return {
        document_id: "doc-p2-last",
        original_filename: "last_item_page2.pdf",
        status: "deleted",
      };
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <DocumentsPage />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("first_page_doc.pdf")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Next/i }));
    await waitFor(() => {
      expect(screen.getByText("last_item_page2.pdf")).toBeInTheDocument();
    });

    await user.click(
      screen.getByRole("button", { name: "Delete last_item_page2.pdf" }),
    );
    await user.click(
      within(screen.getByRole("dialog")).getByRole("button", {
        name: "Delete Document",
      }),
    );

    await waitFor(() => {
      expect(screen.getByText("first_page_doc.pdf")).toBeInTheDocument();
    });
    expect(screen.getByText(/Page 1 of 1/i)).toBeInTheDocument();
  });

  it("clears previous document title and actions immediately when DocumentDetailDrawer switches documents", async () => {
    const docA = makeDoc({
      id: "doc-a",
      original_filename: "first_doc.pdf",
      is_indexed: true,
    });
    const docB = makeDoc({
      id: "doc-b",
      original_filename: "second_doc.pdf",
      is_indexed: false,
    });

    let resolveB!: (doc: DocumentDetailResponse) => void;
    vi.mocked(documentsApi.getDocument).mockImplementation((id) => {
      if (id === "doc-a") {
        return Promise.resolve(docA);
      }
      return new Promise<DocumentDetailResponse>((resolve) => {
        resolveB = resolve;
      });
    });

    const { rerender } = render(
      <DocumentDetailDrawer
        documentId="doc-a"
        refreshVersion={0}
        isIndexing={false}
        isDeleting={false}
        onClose={vi.fn()}
        onIndex={vi.fn()}
        onRequestDelete={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getByText("first_doc.pdf")).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: /Force Reindex/i }),
      ).toBeInTheDocument();
    });

    // Switch directly to doc-b while doc-b is still loading
    rerender(
      <DocumentDetailDrawer
        documentId="doc-b"
        refreshVersion={0}
        isIndexing={false}
        isDeleting={false}
        onClose={vi.fn()}
        onIndex={vi.fn()}
        onRequestDelete={vi.fn()}
      />,
    );

    // Must not flash first_doc.pdf title or actions while doc-b loads
    expect(screen.queryByText("first_doc.pdf")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /Force Reindex/i }),
    ).not.toBeInTheDocument();
    expect(screen.getByText("Loading document…")).toBeInTheDocument();

    resolveB(docB);
    await waitFor(() => {
      expect(screen.getByText("second_doc.pdf")).toBeInTheDocument();
      expect(
        screen.getByRole("button", { name: /Index Document/i }),
      ).toBeInTheDocument();
    });
  });
});
