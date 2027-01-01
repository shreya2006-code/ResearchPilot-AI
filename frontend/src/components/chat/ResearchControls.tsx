import { useEffect, useId, useMemo, useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  FileText,
  Filter,
  Loader2,
  RefreshCw,
  SlidersHorizontal,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  API_LIMITS,
  type DocumentDetailResponse,
  type RetrievalMode,
} from "../../types/api";
import {
  formatNumber,
  getDocumentStatusMeta,
  getIndexingStatusMeta,
} from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

export interface ResearchControlsProps {
  documents: readonly DocumentDetailResponse[];
  totalDocuments: number;
  isLoadingDocuments: boolean;
  documentsError: string | null;
  onRetryDocuments: () => void;
  selectedDocumentIds: readonly string[];
  onChangeSelectedDocumentIds: (ids: string[]) => void;
  mode: RetrievalMode;
  onChangeMode: (mode: RetrievalMode) => void;
  rerank: boolean;
  onChangeRerank: (enabled: boolean) => void;
  topK: number;
  onChangeTopK: (value: number) => void;
  disabled?: boolean;
}

const MODE_OPTIONS: ReadonlyArray<{
  value: RetrievalMode;
  label: string;
  description: string;
}> = [
  {
    value: "hybrid",
    label: "Hybrid",
    description: "Semantic + BM25 with RRF",
  },
  {
    value: "semantic",
    label: "Semantic",
    description: "pgvector cosine similarity",
  },
  {
    value: "bm25",
    label: "BM25",
    description: "Scientific keyword matching",
  },
];

export function ResearchControls({
  documents,
  totalDocuments,
  isLoadingDocuments,
  documentsError,
  onRetryDocuments,
  selectedDocumentIds,
  onChangeSelectedDocumentIds,
  mode,
  onChangeMode,
  rerank,
  onChangeRerank,
  topK,
  onChangeTopK,
  disabled = false,
}: ResearchControlsProps) {
  const [scopeOpen, setScopeOpen] = useState(false);
  const [topKText, setTopKText] = useState<string>(String(topK));
  const rerankId = useId();
  const topKId = useId();

  useEffect(() => {
    setTopKText(String(topK));
  }, [topK]);

  const { indexedDocs, unavailableDocs } = useMemo(() => {
    const indexed: DocumentDetailResponse[] = [];
    const unavailable: DocumentDetailResponse[] = [];
    for (const doc of documents) {
      if (doc.status === "completed" && doc.is_indexed) {
        indexed.push(doc);
      } else {
        unavailable.push(doc);
      }
    }
    return { indexedDocs: indexed, unavailableDocs: unavailable };
  }, [documents]);

  const selectedSet = useMemo(
    () => new Set(selectedDocumentIds),
    [selectedDocumentIds],
  );

  const maxTopK = rerank
    ? API_LIMITS.rerankerCandidateLimit
    : API_LIMITS.maxRetrievalTopK;
  const maxSelectableReached =
    selectedDocumentIds.length >= API_LIMITS.maxQaDocumentIds;
  const isTruncatedList = totalDocuments > documents.length;

  const toggleDocument = (docId: string) => {
    if (selectedSet.has(docId)) {
      onChangeSelectedDocumentIds(
        selectedDocumentIds.filter((id) => id !== docId),
      );
      return;
    }
    if (maxSelectableReached) {
      return;
    }
    onChangeSelectedDocumentIds([...selectedDocumentIds, docId]);
  };

  const handleTopKInput = (raw: string) => {
    if (raw === "") {
      setTopKText("");
      return;
    }
    const trimmed = raw.trim();
    if (/^-\d+$/.test(trimmed)) {
      onChangeTopK(1);
      setTopKText("1");
      return;
    }
    if (!/^\d+$/.test(trimmed)) {
      return;
    }
    const parsed = Number.parseInt(trimmed, 10);
    const clamped = Math.min(maxTopK, Math.max(1, parsed));
    onChangeTopK(clamped);
    setTopKText(String(clamped));
  };

  const handleTopKBlur = () => {
    const trimmed = topKText.trim();
    if (!trimmed) {
      setTopKText(String(topK));
      return;
    }
    const parsed = Number.parseInt(trimmed, 10);
    const normalized = Number.isNaN(parsed)
      ? topK
      : Math.min(maxTopK, Math.max(1, parsed));
    onChangeTopK(normalized);
    setTopKText(String(normalized));
  };

  const scopeSummary =
    selectedDocumentIds.length === 0
      ? "All indexed documents (corpus-wide)"
      : `${selectedDocumentIds.length} selected ${
          selectedDocumentIds.length === 1 ? "document" : "documents"
        }`;

  return (
    <section
      aria-label="Research retrieval controls"
      className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs"
    >
      <div className="flex flex-col gap-3 lg:flex-row lg:flex-wrap lg:items-center lg:justify-between">
        {/* Document Scope Toggle */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setScopeOpen((prev) => !prev)}
            aria-expanded={scopeOpen}
            aria-controls="chat-document-scope-panel"
            disabled={disabled}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-100 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Filter className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
            <span>Scope: {scopeSummary}</span>
            {scopeOpen ? (
              <ChevronUp className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
            )}
          </button>

          {selectedDocumentIds.length > 0 ? (
            <button
              type="button"
              onClick={() => onChangeSelectedDocumentIds([])}
              disabled={disabled}
              className="text-xs font-medium text-indigo-600 hover:text-indigo-700 disabled:opacity-50"
            >
              Reset to corpus-wide
            </button>
          ) : null}
        </div>

        {/* Mode, Rerank, and Top-K Controls */}
        <div className="flex flex-wrap items-center gap-3">
          {/* Retrieval Mode */}
          <div className="flex items-center gap-1.5">
            <SlidersHorizontal
              className="h-3.5 w-3.5 text-slate-400"
              aria-hidden="true"
            />
            <div
              role="group"
              aria-label="Retrieval mode"
              className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5"
            >
              {MODE_OPTIONS.map((option) => {
                const isSelected = mode === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    onClick={() => onChangeMode(option.value)}
                    disabled={disabled}
                    aria-pressed={isSelected}
                    title={option.description}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50 ${
                      isSelected
                        ? "bg-white text-indigo-700 shadow-2xs ring-1 ring-slate-200"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Cross-Encoder Rerank Toggle */}
          <label
            htmlFor={rerankId}
            className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-700 select-none"
          >
            <input
              id={rerankId}
              type="checkbox"
              checked={rerank}
              disabled={disabled}
              onChange={(event) => onChangeRerank(event.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Rerank</span>
          </label>

          {/* Top-K Input */}
          <div className="flex items-center gap-1.5">
            <label
              htmlFor={topKId}
              className="text-xs font-medium text-slate-700"
            >
              Top-K
            </label>
            <input
              id={topKId}
              type="text"
              inputMode="numeric"
              value={topKText}
              disabled={disabled}
              onChange={(event) => handleTopKInput(event.target.value)}
              onBlur={handleTopKBlur}
              aria-describedby={`${topKId}-hint`}
              className="w-16 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-900 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none disabled:opacity-50"
            />
            <span id={`${topKId}-hint`} className="text-[11px] text-slate-500">
              1–{maxTopK}
            </span>
          </div>
        </div>
      </div>

      {/* Expandable Document Scope Selector */}
      {scopeOpen ? (
        <div
          id="chat-document-scope-panel"
          className="mt-3.5 border-t border-slate-200 pt-3.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-xs font-semibold text-slate-800">
                Select Indexed Papers (Optional)
              </p>
              <p className="text-[11px] text-slate-500">
                Leave all unchecked to search across the entire indexed corpus.
                Up to {API_LIMITS.maxQaDocumentIds} documents may be selected.
              </p>
            </div>
            <button
              type="button"
              onClick={onRetryDocuments}
              disabled={isLoadingDocuments}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3 w-3 ${isLoadingDocuments ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span>Refresh list</span>
            </button>
          </div>

          {isTruncatedList ? (
            <p className="mt-2 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-600">
              Showing the latest {formatNumber(documents.length)} of{" "}
              {formatNumber(totalDocuments)} uploaded documents. Corpus-wide
              search covers all indexed papers on the server.
            </p>
          ) : null}

          {maxSelectableReached ? (
            <p className="mt-2 text-[11px] font-medium text-amber-800">
              Maximum of {API_LIMITS.maxQaDocumentIds} documents selected for a
              single question.
            </p>
          ) : null}

          {isLoadingDocuments && documents.length === 0 ? (
            <div className="flex items-center gap-2 py-4 text-xs text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              <span>Loading documents…</span>
            </div>
          ) : documentsError ? (
            <div
              role="alert"
              className="mt-2 flex items-center justify-between gap-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
            >
              <div className="flex items-center gap-2">
                <AlertCircle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                <span>{documentsError}</span>
              </div>
              <button
                type="button"
                onClick={onRetryDocuments}
                className="font-medium underline hover:text-rose-900"
              >
                Retry
              </button>
            </div>
          ) : documents.length === 0 ? (
            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-3 text-xs text-slate-600">
              No uploaded papers found yet.{" "}
              <Link
                to="/documents"
                className="font-medium text-indigo-600 hover:text-indigo-700"
              >
                Upload and index PDFs in Document Library
              </Link>
              .
            </div>
          ) : (
            <div className="mt-2.5 max-h-56 space-y-3 overflow-y-auto pr-1">
              {indexedDocs.length > 0 ? (
                <div className="space-y-1">
                  <p className="text-[11px] font-medium tracking-wide text-slate-500 uppercase">
                    Indexed &amp; Queryable ({indexedDocs.length})
                  </p>
                  {indexedDocs.map((doc) => {
                    const checked = selectedSet.has(doc.id);
                    const checkboxDisabled =
                      disabled || (!checked && maxSelectableReached);
                    return (
                      <label
                        key={doc.id}
                        className={`flex items-center justify-between gap-2 rounded-md border px-2.5 py-1.5 text-xs transition-colors ${
                          checked
                            ? "border-indigo-200 bg-indigo-50/60 text-slate-900"
                            : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                        } ${checkboxDisabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}
                      >
                        <span className="flex min-w-0 items-center gap-2">
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={checkboxDisabled}
                            onChange={() => toggleDocument(doc.id)}
                            className="h-3.5 w-3.5 shrink-0 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                          />
                          <FileText
                            className="h-3.5 w-3.5 shrink-0 text-slate-400"
                            aria-hidden="true"
                          />
                          <span
                            className="truncate font-medium"
                            title={doc.original_filename}
                          >
                            {doc.original_filename}
                          </span>
                        </span>
                        <span className="shrink-0 text-[11px] text-slate-500">
                          {formatNumber(doc.chunk_count)} chunks
                        </span>
                      </label>
                    );
                  })}
                </div>
              ) : (
                <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                  None of the loaded documents are indexed yet. Index completed
                  papers in{" "}
                  <Link
                    to="/documents"
                    className="font-medium underline hover:text-amber-950"
                  >
                    Document Library
                  </Link>{" "}
                  before scoping questions to them.
                </p>
              )}

              {unavailableDocs.length > 0 ? (
                <div className="space-y-1">
                  <p className="text-[11px] font-medium tracking-wide text-slate-400 uppercase">
                    Unavailable / Not Yet Indexed ({unavailableDocs.length})
                  </p>
                  {unavailableDocs.map((doc) => {
                    const statusMeta = getDocumentStatusMeta(doc.status);
                    const indexingMeta = getIndexingStatusMeta(doc);
                    return (
                      <div
                        key={doc.id}
                        aria-disabled="true"
                        className="flex items-center justify-between gap-2 rounded-md border border-slate-100 bg-slate-50/70 px-2.5 py-1.5 text-xs text-slate-500"
                      >
                        <span className="flex min-w-0 items-center gap-2">
                          <input
                            type="checkbox"
                            checked={false}
                            disabled
                            aria-label={`${doc.original_filename} (unavailable for search)`}
                            className="h-3.5 w-3.5 shrink-0 rounded border-slate-200"
                          />
                          <span
                            className="truncate"
                            title={doc.original_filename}
                          >
                            {doc.original_filename}
                          </span>
                        </span>
                        <span className="flex shrink-0 items-center gap-1">
                          <StatusBadge
                            label={
                              doc.status === "completed"
                                ? indexingMeta.label
                                : statusMeta.label
                            }
                            tone={
                              doc.status === "completed"
                                ? indexingMeta.tone
                                : statusMeta.tone
                            }
                          />
                        </span>
                      </div>
                    );
                  })}
                </div>
              ) : null}
            </div>
          )}
        </div>
      ) : null}
    </section>
  );
}
