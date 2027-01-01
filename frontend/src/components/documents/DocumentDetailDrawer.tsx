import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Database,
  FileText,
  Loader2,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { ApiError, isAbortError } from "../../api/client";
import { getDocument } from "../../api/documents";
import type { DocumentDetailResponse } from "../../types/api";
import {
  formatBytes,
  formatDateTime,
  formatNumber,
  getDocumentStatusMeta,
  getIndexingStatusMeta,
} from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

export interface DocumentDetailDrawerProps {
  documentId: string | null;
  refreshVersion: number;
  isIndexing: boolean;
  isDeleting: boolean;
  disableDismiss?: boolean;
  onClose: () => void;
  onIndex: (doc: DocumentDetailResponse, forceReindex: boolean) => void;
  onRequestDelete: (doc: DocumentDetailResponse) => void;
}

export function DocumentDetailDrawer({
  documentId,
  refreshVersion,
  isIndexing,
  isDeleting,
  disableDismiss = false,
  onClose,
  onIndex,
  onRequestDelete,
}: DocumentDetailDrawerProps) {
  const [document, setDocument] = useState<DocumentDetailResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controllerRef = useRef<AbortController | null>(null);
  const requestSeqRef = useRef(0);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasOpenRef = useRef(false);

  const loadDocument = useCallback(async (id: string) => {
    controllerRef.current?.abort();
    const controller = new AbortController();
    controllerRef.current = controller;
    const seq = ++requestSeqRef.current;

    setIsLoading(true);
    setError(null);

    try {
      const detail = await getDocument(id, controller.signal);
      if (!controller.signal.aborted && requestSeqRef.current === seq) {
        setDocument(detail);
      }
    } catch (err) {
      if (
        isAbortError(err) ||
        controller.signal.aborted ||
        requestSeqRef.current !== seq
      ) {
        return;
      }
      setDocument(null);
      setError(
        err instanceof ApiError
          ? err.detail
          : "Failed to load document details.",
      );
    } finally {
      if (!controller.signal.aborted && requestSeqRef.current === seq) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    if (!documentId) {
      controllerRef.current?.abort();
      requestSeqRef.current += 1;
      setDocument(null);
      setError(null);
      setIsLoading(false);
      return;
    }
    setDocument((prev) => (prev?.id === documentId ? prev : null));
    void loadDocument(documentId);
    return () => {
      controllerRef.current?.abort();
    };
  }, [documentId, refreshVersion, loadDocument]);

  useEffect(() => {
    const isOpen = documentId !== null;
    if (isOpen && !wasOpenRef.current) {
      previousFocusRef.current =
        window.document.activeElement instanceof HTMLElement
          ? window.document.activeElement
          : null;
      closeButtonRef.current?.focus();
    } else if (!isOpen && wasOpenRef.current) {
      if (previousFocusRef.current?.isConnected) {
        previousFocusRef.current.focus();
      }
      previousFocusRef.current = null;
    }
    wasOpenRef.current = isOpen;
  }, [documentId]);

  useEffect(() => {
    if (!documentId || disableDismiss) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [documentId, disableDismiss, onClose]);

  if (!documentId) {
    return null;
  }

  const activeDocument =
    document && document.id === documentId ? document : null;
  const statusMeta = activeDocument
    ? getDocumentStatusMeta(activeDocument.status)
    : null;
  const indexingMeta = activeDocument
    ? getIndexingStatusMeta(activeDocument)
    : null;

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-labelledby="document-detail-title"
    >
      <div
        className="fixed inset-0 bg-slate-900/35"
        onClick={() => {
          if (!disableDismiss) {
            onClose();
          }
        }}
        aria-hidden="true"
      />
      <aside className="relative z-50 flex h-full w-full max-w-lg flex-col border-l border-slate-200 bg-white shadow-2xl">
        <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-6 py-4">
          <div className="min-w-0">
            <p className="text-xs font-medium tracking-wide text-slate-500 uppercase">
              Document Details
            </p>
            <h2
              id="document-detail-title"
              className="mt-0.5 truncate text-base font-semibold text-slate-900"
            >
              {activeDocument?.original_filename ?? "Loading document…"}
            </h2>
          </div>
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            disabled={disableDismiss}
            aria-label="Close document details"
            className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5">
          {isLoading ? (
            <div className="flex items-center justify-center gap-2.5 py-12 text-sm text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              <span>Loading document metadata…</span>
            </div>
          ) : error ? (
            <div
              role="alert"
              className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
            >
              <div className="flex items-start gap-2.5">
                <AlertCircle
                  className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
                  aria-hidden="true"
                />
                <div className="space-y-2">
                  <p className="font-medium">Unable to load document</p>
                  <p className="text-xs text-rose-700">{error}</p>
                  <button
                    type="button"
                    onClick={() => void loadDocument(documentId)}
                    className="inline-flex items-center gap-1.5 rounded-md border border-rose-300 bg-white px-2.5 py-1 text-xs font-medium text-rose-800 hover:bg-rose-100/50"
                  >
                    <RefreshCw className="h-3 w-3" aria-hidden="true" />
                    <span>Retry</span>
                  </button>
                </div>
              </div>
            </div>
          ) : activeDocument ? (
            <div className="space-y-6">
              {/* Status summary */}
              <div className="flex flex-wrap items-center gap-2">
                {statusMeta ? (
                  <StatusBadge
                    label={`Ingestion: ${statusMeta.label}`}
                    tone={statusMeta.tone}
                  />
                ) : null}
                {indexingMeta ? (
                  <StatusBadge
                    label={`Index: ${indexingMeta.label}`}
                    tone={indexingMeta.tone}
                  />
                ) : null}
              </div>

              {activeDocument.error_message ? (
                <div
                  role="alert"
                  className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800"
                >
                  <p className="font-semibold text-rose-900">
                    Ingestion error message
                  </p>
                  <p className="mt-1 leading-relaxed">
                    {activeDocument.error_message}
                  </p>
                </div>
              ) : null}

              {/* Indexing summary */}
              <section
                aria-label="Indexing summary"
                className="rounded-lg border border-slate-200 bg-slate-50/80 p-4"
              >
                <div className="flex items-center gap-2 text-xs font-semibold tracking-wide text-slate-700 uppercase">
                  <Database className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
                  <span>Indexing &amp; Retrieval Readiness</span>
                </div>
                <dl className="mt-3 grid grid-cols-2 gap-3 text-sm">
                  <div>
                    <dt className="text-xs text-slate-500">Chunks</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {formatNumber(activeDocument.chunk_count)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-xs text-slate-500">Total Tokens</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {formatNumber(activeDocument.total_tokens)}
                    </dd>
                  </div>
                  <div className="col-span-2">
                    <dt className="text-xs text-slate-500">Embedding Model</dt>
                    <dd className="mt-0.5 font-mono text-xs text-slate-800">
                      {activeDocument.embedding_model ?? "Not indexed"}
                    </dd>
                  </div>
                </dl>
              </section>

              {/* File & persistence metadata */}
              <section aria-label="Document metadata">
                <div className="flex items-center gap-2 text-xs font-semibold tracking-wide text-slate-700 uppercase">
                  <FileText className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                  <span>File Metadata</span>
                </div>
                <dl className="mt-3 divide-y divide-slate-100 rounded-lg border border-slate-200 bg-white text-sm">
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">Document ID</dt>
                    <dd className="truncate font-mono text-xs text-slate-800">
                      {activeDocument.id}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">Pages</dt>
                    <dd className="text-xs font-medium text-slate-900">
                      {activeDocument.page_count !== null
                        ? formatNumber(activeDocument.page_count)
                        : "—"}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">File Size</dt>
                    <dd className="text-xs font-medium text-slate-900">
                      {formatBytes(activeDocument.file_size_bytes)}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">Content Type</dt>
                    <dd className="font-mono text-xs text-slate-700">
                      {activeDocument.content_type}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">SHA-256</dt>
                    <dd
                      title={activeDocument.sha256_hash}
                      className="max-w-[230px] truncate font-mono text-xs text-slate-700"
                    >
                      {activeDocument.sha256_hash}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">Uploaded</dt>
                    <dd className="text-xs text-slate-700">
                      {formatDateTime(activeDocument.created_at)}
                    </dd>
                  </div>
                  <div className="flex items-center justify-between gap-4 px-3.5 py-2.5">
                    <dt className="text-xs text-slate-500">Last Updated</dt>
                    <dd className="text-xs text-slate-700">
                      {formatDateTime(activeDocument.updated_at)}
                    </dd>
                  </div>
                </dl>
              </section>
            </div>
          ) : null}
        </div>

        {/* Footer actions */}
        {activeDocument ? (
          <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-slate-200 bg-slate-50 px-6 py-4">
            <button
              type="button"
              onClick={() => onRequestDelete(activeDocument)}
              disabled={isDeleting || isIndexing}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-white px-3 py-2 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Delete Document</span>
            </button>

            {activeDocument.status === "completed" ? (
              <button
                type="button"
                onClick={() =>
                  onIndex(activeDocument, activeDocument.is_indexed)
                }
                disabled={isIndexing || isDeleting}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isIndexing ? (
                  <>
                    <Loader2
                      className="h-3.5 w-3.5 animate-spin"
                      aria-hidden="true"
                    />
                    <span>
                      {activeDocument.is_indexed ? "Reindexing…" : "Indexing…"}
                    </span>
                  </>
                ) : (
                  <>
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>
                      {activeDocument.is_indexed
                        ? "Force Reindex"
                        : "Index Document"}
                    </span>
                  </>
                )}
              </button>
            ) : (
              <span className="text-xs text-slate-500">
                Only completed documents can be indexed.
              </span>
            )}
          </div>
        ) : null}
      </aside>
    </div>
  );
}
