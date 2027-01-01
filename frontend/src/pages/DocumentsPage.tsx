import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  FileText,
  Filter,
  Loader2,
  RefreshCw,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { ApiError, isAbortError } from "../api/client";
import {
  deleteDocument,
  indexDocument,
  listDocuments,
} from "../api/documents";
import { ConfirmDialog } from "../components/common/ConfirmDialog";
import { StatusBadge } from "../components/common/StatusBadge";
import { DocumentDetailDrawer } from "../components/documents/DocumentDetailDrawer";
import { PdfUploadCard } from "../components/documents/PdfUploadCard";
import { PageHeader } from "../components/layout/PageHeader";
import { API_LIMITS, type DocumentDetailResponse } from "../types/api";
import {
  formatBytes,
  formatNumber,
  formatShortDate,
  getDocumentStatusMeta,
  getIndexingStatusMeta,
} from "../utils/format";

type LocalStatusFilter =
  | "all"
  | "indexed"
  | "not_indexed"
  | "in_progress"
  | "failed";

type ActionNotice =
  | { kind: "success"; message: string }
  | { kind: "error"; message: string };

const PAGE_SIZE_OPTIONS = [10, 20, 50] as const;

export function DocumentsPage() {
  const [limit, setLimit] = useState<number>(API_LIMITS.defaultDocumentListLimit);
  const [offset, setOffset] = useState<number>(0);

  const [documents, setDocuments] = useState<DocumentDetailResponse[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [listError, setListError] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState<string>("");
  const [statusFilter, setStatusFilter] = useState<LocalStatusFilter>("all");

  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [drawerRefreshVersion, setDrawerRefreshVersion] = useState<number>(0);

  const [indexingIds, setIndexingIds] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [deleteTarget, setDeleteTarget] =
    useState<DocumentDetailResponse | null>(null);
  const [isDeleting, setIsDeleting] = useState<boolean>(false);

  const [actionNotice, setActionNotice] = useState<ActionNotice | null>(null);

  const listControllerRef = useRef<AbortController | null>(null);
  const listRequestSeqRef = useRef<number>(0);
  const indexingIdsRef = useRef<Set<string>>(new Set());
  const isDeletingRef = useRef<boolean>(false);
  const latestStateRef = useRef({
    limit,
    offset,
    selectedDocId,
    documentsLength: documents.length,
  });
  latestStateRef.current = {
    limit,
    offset,
    selectedDocId,
    documentsLength: documents.length,
  };

  const loadDocuments = useCallback(
    async (requestedLimit: number, requestedOffset: number) => {
      listControllerRef.current?.abort();
      const controller = new AbortController();
      listControllerRef.current = controller;
      const seq = ++listRequestSeqRef.current;

      setIsLoading(true);
      setListError(null);

      try {
        const response = await listDocuments({
          limit: requestedLimit,
          offset: requestedOffset,
          signal: controller.signal,
        });
        if (!controller.signal.aborted && listRequestSeqRef.current === seq) {
          setDocuments(response.items);
          setTotal(response.total);
        }
      } catch (error) {
        if (
          isAbortError(error) ||
          controller.signal.aborted ||
          listRequestSeqRef.current !== seq
        ) {
          return;
        }
        setListError(
          error instanceof ApiError
            ? error.detail
            : "Failed to load documents.",
        );
      } finally {
        if (!controller.signal.aborted && listRequestSeqRef.current === seq) {
          setIsLoading(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    void loadDocuments(limit, offset);
    return () => {
      listControllerRef.current?.abort();
    };
  }, [limit, offset, loadDocuments]);

  const filteredDocuments = useMemo(() => {
    const normalizedSearch = searchQuery.trim().toLowerCase();
    return documents.filter((doc) => {
      if (
        normalizedSearch &&
        !doc.original_filename.toLowerCase().includes(normalizedSearch)
      ) {
        return false;
      }

      switch (statusFilter) {
        case "indexed":
          return doc.is_indexed;
        case "not_indexed":
          return doc.status === "completed" && !doc.is_indexed;
        case "in_progress":
          return doc.status === "pending" || doc.status === "processing";
        case "failed":
          return doc.status === "failed";
        case "all":
        default:
          return true;
      }
    });
  }, [documents, searchQuery, statusFilter]);

  const hasActiveLocalFilter =
    searchQuery.trim().length > 0 || statusFilter !== "all";

  const handleUploadComplete = () => {
    const { limit: currentLimit, offset: currentOffset } =
      latestStateRef.current;
    if (currentOffset !== 0) {
      setOffset(0);
    } else {
      void loadDocuments(currentLimit, 0);
    }
  };

  const handleRefresh = () => {
    const {
      limit: currentLimit,
      offset: currentOffset,
      selectedDocId: currentSelected,
    } = latestStateRef.current;
    setActionNotice(null);
    void loadDocuments(currentLimit, currentOffset);
    if (currentSelected) {
      setDrawerRefreshVersion((v) => v + 1);
    }
  };

  const handleIndexDocument = async (
    doc: DocumentDetailResponse,
    forceReindex: boolean,
  ) => {
    if (indexingIdsRef.current.has(doc.id)) {
      return;
    }

    setActionNotice(null);
    indexingIdsRef.current.add(doc.id);
    setIndexingIds(new Set(indexingIdsRef.current));

    try {
      const result = await indexDocument(doc.id, { forceReindex });
      setActionNotice({
        kind: "success",
        message: `${result.reindexed ? "Reindexed" : "Indexed"} "${doc.original_filename}" (${formatNumber(result.chunk_count)} chunks, ${formatNumber(result.total_tokens)} tokens).`,
      });
      const {
        limit: currentLimit,
        offset: currentOffset,
        selectedDocId: currentSelected,
      } = latestStateRef.current;
      await loadDocuments(currentLimit, currentOffset);
      if (currentSelected === doc.id) {
        setDrawerRefreshVersion((v) => v + 1);
      }
    } catch (error) {
      const message =
        error instanceof ApiError
          ? error.detail
          : `Failed to index "${doc.original_filename}".`;
      setActionNotice({
        kind: "error",
        message: `Indexing failed for "${doc.original_filename}": ${message}`,
      });
    } finally {
      indexingIdsRef.current.delete(doc.id);
      setIndexingIds(new Set(indexingIdsRef.current));
    }
  };

  const handleConfirmDelete = async () => {
    if (!deleteTarget || isDeletingRef.current) {
      return;
    }

    const target = deleteTarget;
    isDeletingRef.current = true;
    setIsDeleting(true);
    setActionNotice(null);

    try {
      const result = await deleteDocument(target.id);
      setDeleteTarget(null);
      const {
        limit: currentLimit,
        offset: currentOffset,
        selectedDocId: currentSelected,
        documentsLength,
      } = latestStateRef.current;

      if (currentSelected === target.id) {
        setSelectedDocId(null);
      }
      setActionNotice({
        kind: "success",
        message: `Deleted "${result.original_filename}" and cleared its indexed chunks.`,
      });

      const willEmptyCurrentPage = documentsLength <= 1 && currentOffset > 0;
      if (willEmptyCurrentPage) {
        setOffset(Math.max(0, currentOffset - currentLimit));
      } else {
        await loadDocuments(currentLimit, currentOffset);
      }
    } catch (error) {
      setDeleteTarget(null);
      setActionNotice({
        kind: "error",
        message:
          error instanceof ApiError
            ? error.detail
            : `Failed to delete "${target.original_filename}".`,
      });
    } finally {
      isDeletingRef.current = false;
      setIsDeleting(false);
    }
  };

  const currentPage = Math.floor(offset / limit) + 1;
  const totalPages = Math.max(1, Math.ceil(total / limit));
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(total, offset + documents.length);
  const canGoPrev = offset > 0 && !isLoading;
  const canGoNext = offset + limit < total && !isLoading;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Document Library"
        description="Upload scientific PDFs, monitor extraction and pgvector indexing readiness, inspect metadata, and manage indexed documents."
        actions={
          <button
            type="button"
            onClick={handleRefresh}
            disabled={isLoading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 shadow-2xs transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>Refresh Library</span>
          </button>
        }
      />

      {/* Upload Section */}
      <PdfUploadCard
        title="Upload Research PDF"
        description="PDF only · Max 25 MB · Up to 500 pages · Optional automatic chunking & pgvector indexing"
        onUploadComplete={handleUploadComplete}
        onIndexComplete={(indexResult) => {
          const {
            limit: currentLimit,
            offset: currentOffset,
            selectedDocId: currentSelected,
          } = latestStateRef.current;
          void loadDocuments(currentLimit, currentOffset);
          if (currentSelected === indexResult.document_id) {
            setDrawerRefreshVersion((v) => v + 1);
          }
        }}
      />

      {/* Action Feedback Banner */}
      {actionNotice ? (
        <div
          role={actionNotice.kind === "error" ? "alert" : "status"}
          className={`flex items-start justify-between gap-3 rounded-xl border px-4 py-3 text-sm ${
            actionNotice.kind === "error"
              ? "border-rose-200 bg-rose-50 text-rose-800"
              : "border-emerald-200 bg-emerald-50 text-emerald-900"
          }`}
        >
          <div className="flex items-start gap-2.5">
            {actionNotice.kind === "error" ? (
              <AlertCircle
                className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
                aria-hidden="true"
              />
            ) : (
              <CheckCircle2
                className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600"
                aria-hidden="true"
              />
            )}
            <span>{actionNotice.message}</span>
          </div>
          <button
            type="button"
            onClick={() => setActionNotice(null)}
            aria-label="Dismiss notification"
            className="rounded p-0.5 opacity-70 hover:opacity-100"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      ) : null}

      {/* Library Table Card */}
      <section
        aria-labelledby="library-table-heading"
        className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
      >
        {/* Local filter toolbar */}
        <div className="border-b border-slate-200 px-5 py-4">
          <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <h2
                id="library-table-heading"
                className="text-sm font-semibold text-slate-900"
              >
                Ingested Documents ({formatNumber(total)})
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Local filter applies only to the {formatNumber(documents.length)}{" "}
                documents loaded on this page.
              </p>
            </div>

            <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
              <div className="relative">
                <Search
                  className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-slate-400"
                  aria-hidden="true"
                />
                <input
                  type="search"
                  value={searchQuery}
                  onChange={(event) => setSearchQuery(event.target.value)}
                  placeholder="Filter loaded page by filename…"
                  aria-label="Filter loaded page by filename"
                  className="w-full rounded-lg border border-slate-200 bg-white py-1.5 pr-3 pl-8 text-xs text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none sm:w-64"
                />
              </div>

              <div className="flex items-center gap-2">
                <div className="relative flex items-center">
                  <Filter
                    className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400"
                    aria-hidden="true"
                  />
                  <select
                    aria-label="Filter loaded page by status"
                    value={statusFilter}
                    onChange={(event) =>
                      setStatusFilter(event.target.value as LocalStatusFilter)
                    }
                    className="rounded-lg border border-slate-200 bg-white py-1.5 pr-7 pl-8 text-xs text-slate-700 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                  >
                    <option value="all">All statuses (this page)</option>
                    <option value="indexed">Indexed</option>
                    <option value="not_indexed">Not indexed</option>
                    <option value="in_progress">Pending / Processing</option>
                    <option value="failed">Failed</option>
                  </select>
                </div>

                <select
                  aria-label="Documents per page"
                  value={limit}
                  onChange={(event) => {
                    setLimit(Number(event.target.value));
                    setOffset(0);
                  }}
                  className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none"
                >
                  {PAGE_SIZE_OPTIONS.map((size) => (
                    <option key={size} value={size}>
                      {size} / page
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {hasActiveLocalFilter ? (
            <div className="mt-2.5 flex items-center justify-between text-xs text-slate-600">
              <span>
                Showing {formatNumber(filteredDocuments.length)} of{" "}
                {formatNumber(documents.length)} loaded documents on page{" "}
                {currentPage}.
              </span>
              <button
                type="button"
                onClick={() => {
                  setSearchQuery("");
                  setStatusFilter("all");
                }}
                className="font-medium text-indigo-600 hover:text-indigo-700"
              >
                Clear local filters
              </button>
            </div>
          ) : null}
        </div>

        {/* Content body: loading / error / empty / table */}
        {listError ? (
          <div role="alert" className="p-6">
            <div className="flex flex-col gap-3 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3.5 text-sm text-rose-800 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-start gap-2.5">
                <AlertCircle
                  className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-medium">Unable to load documents</p>
                  <p className="text-xs text-rose-700">{listError}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => void loadDocuments(limit, offset)}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100/50"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Retry</span>
              </button>
            </div>
          </div>
        ) : isLoading && documents.length === 0 ? (
          <div
            className="flex items-center justify-center gap-2.5 py-14 text-sm text-slate-500"
            aria-busy="true"
          >
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            <span>Loading documents…</span>
          </div>
        ) : documents.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-slate-400">
              <FileText className="h-6 w-6" aria-hidden="true" />
            </div>
            <h3 className="mt-3 text-sm font-semibold text-slate-900">
              Your document library is empty
            </h3>
            <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
              Upload your first scientific PDF above. You can ingest papers
              immediately and index them individually or enable automatic
              indexing during upload.
            </p>
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div className="px-6 py-12 text-center">
            <p className="text-sm font-medium text-slate-900">
              No documents on this page match your filter
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Adjust or clear your local page filters, or navigate to another
              page.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
              <thead className="bg-slate-50 text-xs font-medium tracking-wide text-slate-500 uppercase">
                <tr>
                  <th scope="col" className="px-5 py-3">
                    Document
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Ingestion
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Indexing
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Pages / Chunks
                  </th>
                  <th scope="col" className="px-4 py-3">
                    Uploaded
                  </th>
                  <th scope="col" className="px-5 py-3 text-right">
                    Actions
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {filteredDocuments.map((doc) => {
                  const statusMeta = getDocumentStatusMeta(doc.status);
                  const indexingMeta = getIndexingStatusMeta(doc);
                  const isRowIndexing = indexingIds.has(doc.id);

                  return (
                    <tr
                      key={doc.id}
                      className="transition-colors hover:bg-slate-50/75"
                    >
                      <td className="max-w-xs px-5 py-3.5">
                        <button
                          type="button"
                          onClick={() => setSelectedDocId(doc.id)}
                          className="block max-w-full truncate text-left font-medium text-slate-900 hover:text-indigo-600"
                          title={doc.original_filename}
                        >
                          {doc.original_filename}
                        </button>
                        <p className="mt-0.5 text-xs text-slate-500">
                          {formatBytes(doc.file_size_bytes)}
                          {doc.error_message ? (
                            <span className="ml-2 text-rose-600">
                              · {doc.error_message}
                            </span>
                          ) : null}
                        </p>
                      </td>
                      <td className="px-4 py-3.5 whitespace-nowrap">
                        <StatusBadge
                          label={statusMeta.label}
                          tone={statusMeta.tone}
                        />
                      </td>
                      <td className="px-4 py-3.5 whitespace-nowrap">
                        <StatusBadge
                          label={indexingMeta.label}
                          tone={indexingMeta.tone}
                        />
                      </td>
                      <td className="px-4 py-3.5 text-xs whitespace-nowrap text-slate-700">
                        <div>
                          {doc.page_count !== null
                            ? `${formatNumber(doc.page_count)} pages`
                            : "— pages"}
                        </div>
                        <div className="text-slate-500">
                          {formatNumber(doc.chunk_count)} chunks
                        </div>
                      </td>
                      <td className="px-4 py-3.5 text-xs whitespace-nowrap text-slate-600">
                        {formatShortDate(doc.created_at)}
                      </td>
                      <td className="px-5 py-3.5 text-right whitespace-nowrap">
                        <div className="inline-flex items-center justify-end gap-1.5">
                          <button
                            type="button"
                            onClick={() => setSelectedDocId(doc.id)}
                            aria-label={`View details for ${doc.original_filename}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                          >
                            <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                            <span>Details</span>
                          </button>

                          {doc.status === "completed" ? (
                            <button
                              type="button"
                              onClick={() =>
                                void handleIndexDocument(doc, doc.is_indexed)
                              }
                              disabled={isRowIndexing}
                              aria-label={
                                doc.is_indexed
                                  ? `Reindex ${doc.original_filename}`
                                  : `Index ${doc.original_filename}`
                              }
                              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
                                doc.is_indexed
                                  ? "border border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                                  : "bg-indigo-600 text-white hover:bg-indigo-700"
                              }`}
                            >
                              {isRowIndexing ? (
                                <>
                                  <Loader2
                                    className="h-3.5 w-3.5 animate-spin"
                                    aria-hidden="true"
                                  />
                                  <span>Indexing…</span>
                                </>
                              ) : (
                                <>
                                  <RefreshCw
                                    className="h-3.5 w-3.5"
                                    aria-hidden="true"
                                  />
                                  <span>
                                    {doc.is_indexed ? "Reindex" : "Index"}
                                  </span>
                                </>
                              )}
                            </button>
                          ) : null}

                          <button
                            type="button"
                            onClick={() => setDeleteTarget(doc)}
                            disabled={isRowIndexing || isDeleting}
                            aria-label={`Delete ${doc.original_filename}`}
                            className="inline-flex items-center gap-1 rounded-md border border-rose-200 bg-white px-2.5 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:cursor-not-allowed disabled:opacity-50"
                          >
                            <Trash2
                              className="h-3.5 w-3.5"
                              aria-hidden="true"
                            />
                            <span className="sr-only sm:not-sr-only">
                              Delete
                            </span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {/* Pagination footer */}
        <div className="flex flex-col gap-3 border-t border-slate-200 bg-slate-50/70 px-5 py-3 text-xs text-slate-600 sm:flex-row sm:items-center sm:justify-between">
          <div>
            Showing {formatNumber(rangeStart)}–{formatNumber(rangeEnd)} of{" "}
            {formatNumber(total)} documents · Page {formatNumber(currentPage)}{" "}
            of {formatNumber(totalPages)}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setOffset(Math.max(0, offset - limit))}
              disabled={!canGoPrev}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Previous</span>
            </button>
            <button
              type="button"
              onClick={() => setOffset(offset + limit)}
              disabled={!canGoNext}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <span>Next</span>
              <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      </section>

      {/* Detail Slide-Over Drawer */}
      <DocumentDetailDrawer
        documentId={selectedDocId}
        refreshVersion={drawerRefreshVersion}
        isIndexing={selectedDocId !== null && indexingIds.has(selectedDocId)}
        isDeleting={isDeleting}
        disableDismiss={deleteTarget !== null || isDeleting}
        onClose={() => setSelectedDocId(null)}
        onIndex={(doc, force) => void handleIndexDocument(doc, force)}
        onRequestDelete={(doc) => setDeleteTarget(doc)}
      />

      {/* Delete Confirmation Modal */}
      <ConfirmDialog
        open={deleteTarget !== null}
        title="Delete document permanently?"
        description={
          deleteTarget
            ? `Deleting "${deleteTarget.original_filename}" will permanently remove the document record, extracted pages, indexed chunks, embeddings, and stored PDF file.`
            : ""
        }
        confirmLabel="Delete Document"
        destructive
        isBusy={isDeleting}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => {
          if (!isDeleting) setDeleteTarget(null);
        }}
      />
    </div>
  );
}
