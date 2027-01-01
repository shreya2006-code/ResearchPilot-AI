import { useEffect, useId, useMemo, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  FileText,
  GitCompareArrows,
  Info,
  Loader2,
  RefreshCw,
  SlidersHorizontal,
  Square,
  Trash2,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  API_LIMITS,
  type DocumentDetailResponse,
  type RetrievalMode,
} from "../../types/api";
import {
  COMPARISON_CONCURRENCY,
  COMPARISON_DIMENSIONS,
  DEFAULT_SELECTED_DIMENSION_IDS,
  MAX_COMPARISON_PAPERS,
  MAX_CUSTOM_DIMENSION_LENGTH,
  MIN_COMPARISON_PAPERS,
  normalizeCustomDimension,
  validateCustomDimension,
  type BuiltInDimensionId,
} from "../../utils/comparison";
import {
  formatNumber,
  formatShortDate,
  getDocumentStatusMeta,
  getIndexingStatusMeta,
} from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

export interface ComparisonSetupPanelProps {
  documents: readonly DocumentDetailResponse[];
  totalDocuments: number;
  isLoadingDocuments: boolean;
  documentsError: string | null;
  onRefreshDocuments: () => void;
  selectedPaperIds: readonly string[];
  onChangeSelectedPaperIds: (ids: string[]) => void;
  selectedDimensionIds: readonly BuiltInDimensionId[];
  onChangeSelectedDimensionIds: (ids: BuiltInDimensionId[]) => void;
  customDimensionText: string;
  onChangeCustomDimensionText: (text: string) => void;
  mode: RetrievalMode;
  onChangeMode: (mode: RetrievalMode) => void;
  rerank: boolean;
  onChangeRerank: (enabled: boolean) => void;
  topK: number;
  onChangeTopK: (value: number) => void;
  isRunning: boolean;
  canCancel?: boolean;
  hasComparisonRun: boolean;
  hasSetupChanged: boolean;
  onGenerate: () => void;
  onCancel: () => void;
  onClear: () => void;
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

export function ComparisonSetupPanel({
  documents,
  totalDocuments,
  isLoadingDocuments,
  documentsError,
  onRefreshDocuments,
  selectedPaperIds,
  onChangeSelectedPaperIds,
  selectedDimensionIds,
  onChangeSelectedDimensionIds,
  customDimensionText,
  onChangeCustomDimensionText,
  mode,
  onChangeMode,
  rerank,
  onChangeRerank,
  topK,
  onChangeTopK,
  isRunning,
  canCancel = isRunning,
  hasComparisonRun,
  hasSetupChanged,
  onGenerate,
  onCancel,
  onClear,
}: ComparisonSetupPanelProps) {
  const [topKText, setTopKText] = useState<string>(String(topK));
  const rerankId = useId();
  const topKId = useId();
  const customDimId = useId();
  const customDimErrorId = `${customDimId}-error`;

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

  const selectedPaperSet = useMemo(
    () => new Set(selectedPaperIds),
    [selectedPaperIds],
  );
  const selectedDimensionSet = useMemo(
    () => new Set<BuiltInDimensionId>(selectedDimensionIds),
    [selectedDimensionIds],
  );

  const customDimensionError = validateCustomDimension(customDimensionText);
  const normalizedCustomLength = normalizeCustomDimension(
    customDimensionText,
  ).length;
  const hasCustomDimension =
    normalizedCustomLength > 0 && customDimensionError === null;
  const totalDimensionCount =
    selectedDimensionIds.length + (hasCustomDimension ? 1 : 0);
  const queryCount = selectedPaperIds.length * totalDimensionCount;

  const maxTopK = rerank
    ? API_LIMITS.rerankerCandidateLimit
    : API_LIMITS.maxRetrievalTopK;
  const maxPapersReached = selectedPaperIds.length >= MAX_COMPARISON_PAPERS;
  const isTruncatedList = totalDocuments > documents.length;

  const canGenerate =
    !isRunning &&
    selectedPaperIds.length >= MIN_COMPARISON_PAPERS &&
    selectedPaperIds.length <= MAX_COMPARISON_PAPERS &&
    totalDimensionCount >= 1 &&
    customDimensionError === null;

  const togglePaper = (docId: string) => {
    if (selectedPaperSet.has(docId)) {
      onChangeSelectedPaperIds(selectedPaperIds.filter((id) => id !== docId));
      return;
    }
    if (maxPapersReached) {
      return;
    }
    onChangeSelectedPaperIds([...selectedPaperIds, docId]);
  };

  const toggleDimension = (dimId: BuiltInDimensionId) => {
    if (selectedDimensionSet.has(dimId)) {
      onChangeSelectedDimensionIds(
        selectedDimensionIds.filter((id) => id !== dimId),
      );
      return;
    }
    // Keep canonical order from COMPARISON_DIMENSIONS
    const nextSet = new Set<BuiltInDimensionId>([
      ...selectedDimensionIds,
      dimId,
    ]);
    onChangeSelectedDimensionIds(
      COMPARISON_DIMENSIONS.filter((dim) => nextSet.has(dim.id)).map(
        (dim) => dim.id,
      ),
    );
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

  let disabledReason: string | null = null;
  if (selectedPaperIds.length < MIN_COMPARISON_PAPERS) {
    disabledReason = `Select at least ${MIN_COMPARISON_PAPERS} indexed papers to compare.`;
  } else if (customDimensionError) {
    disabledReason = customDimensionError;
  } else if (totalDimensionCount === 0) {
    disabledReason = "Select at least 1 comparison dimension or enter a custom dimension.";
  }

  return (
    <section
      aria-label="Comparison setup"
      className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs"
    >
      {/* Stale Selection Banner */}
      {hasComparisonRun && hasSetupChanged ? (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950"
        >
          <div className="flex items-center gap-2">
            <AlertTriangle
              className="h-4 w-4 shrink-0 text-amber-600"
              aria-hidden="true"
            />
            <span className="font-medium">
              Selection changed — regenerate to update the comparison matrix
              below.
            </span>
          </div>
          {canGenerate ? (
            <button
              type="button"
              onClick={onGenerate}
              className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-900 hover:bg-amber-100/70"
            >
              Regenerate Now
            </button>
          ) : null}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Column 1: Paper Multi-Selector */}
        <div className="space-y-3 lg:col-span-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                1. Select Indexed Papers ({selectedPaperIds.length} /{" "}
                {MAX_COMPARISON_PAPERS})
              </h2>
              <p className="text-xs text-slate-500">
                Choose {MIN_COMPARISON_PAPERS}–{MAX_COMPARISON_PAPERS} completed,
                indexed papers to compare side by side.
              </p>
            </div>
            <button
              type="button"
              onClick={onRefreshDocuments}
              disabled={isLoadingDocuments}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3 w-3 ${isLoadingDocuments ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
              <span>Refresh list</span>
            </button>
          </div>

          {isTruncatedList ? (
            <p className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
              Showing the latest {formatNumber(documents.length)} of{" "}
              {formatNumber(totalDocuments)} uploaded documents.
            </p>
          ) : null}

          {maxPapersReached ? (
            <p className="text-xs font-medium text-indigo-700">
              Maximum of {MAX_COMPARISON_PAPERS} papers selected. Uncheck a
              paper to choose another.
            </p>
          ) : null}

          {isLoadingDocuments && documents.length === 0 ? (
            <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-4 py-6 text-xs text-slate-600">
              <Loader2 className="h-4 w-4 animate-spin text-indigo-600" aria-hidden="true" />
              <span>Loading indexed papers…</span>
            </div>
          ) : documentsError ? (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800"
            >
              <div className="flex items-center gap-2">
                <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>{documentsError}</span>
              </div>
              <button
                type="button"
                onClick={onRefreshDocuments}
                className="font-medium underline hover:text-rose-950"
              >
                Retry
              </button>
            </div>
          ) : documents.length === 0 ? (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-600">
              <p className="font-medium text-slate-800">
                No uploaded papers found yet.
              </p>
              <p className="mt-1">
                Upload and index at least {MIN_COMPARISON_PAPERS} research PDFs
                before running a cross-paper comparison.
              </p>
              <Link
                to="/documents"
                className="mt-2.5 inline-flex items-center rounded-md border border-indigo-200 bg-indigo-50 px-3 py-1.5 font-medium text-indigo-700 hover:bg-indigo-100"
              >
                Go to Document Library
              </Link>
            </div>
          ) : (
            <div className="space-y-3">
              {indexedDocs.length < MIN_COMPARISON_PAPERS ? (
                <div
                  role="status"
                  className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950"
                >
                  <Info
                    className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
                    aria-hidden="true"
                  />
                  <div className="space-y-1">
                    <p className="font-medium">
                      At least {MIN_COMPARISON_PAPERS} indexed papers are
                      required for comparison (currently {indexedDocs.length}{" "}
                      indexed).
                    </p>
                    <p className="text-amber-900">
                      Upload or index additional PDFs in the{" "}
                      <Link
                        to="/documents"
                        className="font-medium underline hover:text-amber-950"
                      >
                        Document Library
                      </Link>
                      .
                    </p>
                  </div>
                </div>
              ) : null}

              <div className="max-h-72 space-y-3 overflow-y-auto pr-1">
                {indexedDocs.length > 0 ? (
                  <div className="space-y-1.5">
                    <p className="text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
                      Indexed &amp; Ready ({indexedDocs.length})
                    </p>
                    {indexedDocs.map((doc) => {
                      const checked = selectedPaperSet.has(doc.id);
                      const disabled =
                        isRunning || (!checked && maxPapersReached);
                      return (
                        <label
                          key={doc.id}
                          className={`flex items-start justify-between gap-2.5 rounded-lg border px-3 py-2 text-xs transition-colors ${
                            checked
                              ? "border-indigo-300 bg-indigo-50/60 text-slate-900"
                              : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                          } ${disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}
                        >
                          <span className="flex min-w-0 items-start gap-2.5">
                            <input
                              type="checkbox"
                              checked={checked}
                              disabled={disabled}
                              onChange={() => togglePaper(doc.id)}
                              className="mt-0.5 h-3.5 w-3.5 shrink-0 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                            />
                            <FileText
                              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400"
                              aria-hidden="true"
                            />
                            <span className="min-w-0">
                              <span
                                className="block truncate font-medium text-slate-900"
                                title={doc.original_filename}
                              >
                                {doc.original_filename}
                              </span>
                              <span className="mt-0.5 block text-[11px] text-slate-500">
                                {doc.page_count != null
                                  ? `${formatNumber(doc.page_count)} pages · `
                                  : ""}
                                {formatNumber(doc.chunk_count)} chunks ·{" "}
                                {formatShortDate(doc.created_at)}
                              </span>
                            </span>
                          </span>
                          <StatusBadge label="Indexed" tone="success" />
                        </label>
                      );
                    })}
                  </div>
                ) : null}

                {unavailableDocs.length > 0 ? (
                  <div className="space-y-1.5">
                    <p className="text-[11px] font-semibold tracking-wide text-slate-400 uppercase">
                      Unavailable / Not Indexed ({unavailableDocs.length})
                    </p>
                    {unavailableDocs.map((doc) => {
                      const statusMeta = getDocumentStatusMeta(doc.status);
                      const indexingMeta = getIndexingStatusMeta(doc);
                      return (
                        <div
                          key={doc.id}
                          aria-disabled="true"
                          className="flex items-center justify-between gap-2 rounded-lg border border-slate-100 bg-slate-50/80 px-3 py-2 text-xs text-slate-500"
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <input
                              type="checkbox"
                              checked={false}
                              disabled
                              aria-label={`${doc.original_filename} (unavailable for comparison)`}
                              className="h-3.5 w-3.5 shrink-0 rounded border-slate-200"
                            />
                            <span
                              className="truncate"
                              title={doc.original_filename}
                            >
                              {doc.original_filename}
                            </span>
                          </span>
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
                        </div>
                      );
                    })}
                  </div>
                ) : null}
              </div>
            </div>
          )}
        </div>

        {/* Column 2: Comparison Dimensions + Custom Dimension */}
        <div className="space-y-3 lg:col-span-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                2. Comparison Dimensions ({totalDimensionCount} selected)
              </h2>
              <p className="text-xs text-slate-500">
                Three core dimensions are preselected; enable additional
                dimensions or add a custom aspect.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={isRunning}
                onClick={() =>
                  onChangeSelectedDimensionIds([
                    ...DEFAULT_SELECTED_DIMENSION_IDS,
                  ])
                }
                className="text-xs font-medium text-indigo-600 hover:text-indigo-700 disabled:opacity-50"
              >
                Defaults (3)
              </button>
              <span className="text-slate-300" aria-hidden="true">
                ·
              </span>
              <button
                type="button"
                disabled={isRunning}
                onClick={() =>
                  onChangeSelectedDimensionIds(
                    COMPARISON_DIMENSIONS.map((d) => d.id),
                  )
                }
                className="text-xs font-medium text-slate-600 hover:text-slate-900 disabled:opacity-50"
              >
                Select all ({COMPARISON_DIMENSIONS.length})
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {COMPARISON_DIMENSIONS.map((dimension) => {
              const checked = selectedDimensionSet.has(dimension.id);
              return (
                <label
                  key={dimension.id}
                  className={`flex items-start gap-2 rounded-lg border px-2.5 py-2 text-xs transition-colors ${
                    checked
                      ? "border-indigo-300 bg-indigo-50/50 text-slate-900"
                      : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                  } ${isRunning ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    disabled={isRunning}
                    onChange={() => toggleDimension(dimension.id)}
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                  />
                  <span className="min-w-0">
                    <span className="block font-medium text-slate-900">
                      {dimension.label}
                    </span>
                    <span className="mt-0.5 block text-[11px] leading-snug text-slate-500">
                      {dimension.description}
                    </span>
                  </span>
                </label>
              );
            })}
          </div>

          {/* Optional Custom Dimension */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor={customDimId}
                className="text-xs font-medium text-slate-700"
              >
                Custom Dimension (Optional)
              </label>
              <span
                className={`text-[11px] ${
                  customDimensionError
                    ? "font-medium text-rose-700"
                    : "text-slate-500"
                }`}
              >
                {normalizedCustomLength} / {MAX_CUSTOM_DIMENSION_LENGTH}
              </span>
            </div>
            <input
              id={customDimId}
              type="text"
              value={customDimensionText}
              disabled={isRunning}
              onChange={(event) =>
                onChangeCustomDimensionText(event.target.value)
              }
              placeholder="e.g., Computational cost and training hardware requirements"
              aria-invalid={customDimensionError ? true : undefined}
              aria-describedby={
                customDimensionError ? customDimErrorId : undefined
              }
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none disabled:bg-slate-100 disabled:text-slate-500"
            />
            {customDimensionError ? (
              <p
                id={customDimErrorId}
                role="alert"
                className="text-xs text-rose-700"
              >
                {customDimensionError}
              </p>
            ) : null}
          </div>
        </div>
      </div>

      {/* Footer: Retrieval Settings + Exact Query Count + Action Buttons */}
      <div className="flex flex-col gap-4 border-t border-slate-200 pt-4 xl:flex-row xl:items-center xl:justify-between">
        {/* Retrieval Settings */}
        <div className="flex flex-wrap items-center gap-3">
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
                    disabled={isRunning}
                    aria-pressed={isSelected}
                    title={option.description}
                    onClick={() => onChangeMode(option.value)}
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

          <label
            htmlFor={rerankId}
            className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-700 select-none"
          >
            <input
              id={rerankId}
              type="checkbox"
              checked={rerank}
              disabled={isRunning}
              onChange={(event) => onChangeRerank(event.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Rerank</span>
          </label>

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
              disabled={isRunning}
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

        {/* Exact Request Cost + Run Controls */}
        <div className="flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:justify-end">
          <p className="text-xs text-slate-600" data-testid="comparison-query-cost">
            {disabledReason ? (
              <span className="text-slate-500">{disabledReason}</span>
            ) : (
              <>
                <span className="font-semibold text-slate-900">
                  Runs {formatNumber(queryCount)} grounded{" "}
                  {queryCount === 1 ? "query" : "queries"}
                </span>{" "}
                <span className="text-slate-500">
                  ({selectedPaperIds.length} papers × {totalDimensionCount}{" "}
                  {totalDimensionCount === 1 ? "dimension" : "dimensions"}, max{" "}
                  {COMPARISON_CONCURRENCY} concurrent)
                </span>
              </>
            )}
          </p>

          <div className="flex flex-wrap items-center gap-2">
            {canCancel ? (
              <button
                type="button"
                onClick={onCancel}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                <span>Cancel Run</span>
              </button>
            ) : null}

            {hasComparisonRun ? (
              <button
                type="button"
                onClick={onClear}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Clear Comparison</span>
              </button>
            ) : null}

            <button
              type="button"
              onClick={onGenerate}
              disabled={!canGenerate}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white shadow-2xs transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isRunning ? (
                <>
                  <Loader2
                    className="h-3.5 w-3.5 animate-spin"
                    aria-hidden="true"
                  />
                  <span>Generating…</span>
                </>
              ) : (
                <>
                  <GitCompareArrows className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {hasComparisonRun
                      ? "Regenerate Comparison"
                      : "Generate Comparison"}
                  </span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
