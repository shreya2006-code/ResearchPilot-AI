import { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Download,
  FileText,
  Filter,
  Flame,
  Info,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Tag,
  Trash2,
  Upload,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  API_LIMITS,
  type DocumentDetailResponse,
  type RetrievalMode,
} from "../../types/api";
import {
  EVALUATION_ARM_PRESETS,
  getEffectiveMaxTopK,
  isValidUuid,
  MAX_EVALUATION_QUERIES,
  MAX_IMPORT_SUITE_BYTES,
  parseEvaluationSuiteJson,
  parseSafePageNumberInput,
  type EvaluationArmConfig,
  type EvaluationQueryCase,
  type QueryRelevanceLabels,
} from "../../utils/evaluation";
import {
  formatNumber,
  getDocumentStatusMeta,
  getIndexingStatusMeta,
} from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

export interface EvaluationSetupPanelProps {
  documents: readonly DocumentDetailResponse[];
  totalDocuments: number;
  isLoadingDocuments: boolean;
  documentsError: string | null;
  onRefreshDocuments: () => void;
  armA: EvaluationArmConfig;
  armB: EvaluationArmConfig;
  onChangeArmA: (arm: EvaluationArmConfig) => void;
  onChangeArmB: (arm: EvaluationArmConfig) => void;
  topK: number;
  onChangeTopK: (value: number) => void;
  selectedDocumentIds: readonly string[];
  onChangeSelectedDocumentIds: (ids: string[]) => void;
  warmupEnabled: boolean;
  onChangeWarmupEnabled: (enabled: boolean) => void;
  includeQa: boolean;
  onChangeIncludeQa: (enabled: boolean) => void;
  queries: readonly EvaluationQueryCase[];
  onAddQuery: (queryText?: string) => void;
  onUpdateQueryText: (queryId: string, text: string) => void;
  onUpdateQueryLabels: (
    queryId: string,
    updater: (prev: QueryRelevanceLabels) => QueryRelevanceLabels,
  ) => void;
  onRemoveQuery: (queryId: string) => void;
  onImportSuite: (imported: EvaluationQueryCase[]) => void;
  onExportSuite: () => void;
  isRunning: boolean;
  hasRun: boolean;
  hasSetupChanged: boolean;
  onRun: () => void;
  onCancel: () => void;
  onClearResults: () => void;
}

const MODE_OPTIONS: ReadonlyArray<{
  value: RetrievalMode;
  label: string;
}> = [
  { value: "semantic", label: "Semantic" },
  { value: "bm25", label: "BM25" },
  { value: "hybrid", label: "Hybrid" },
];

function formatArmLabel(mode: RetrievalMode, rerank: boolean): string {
  const modeLabel =
    mode === "semantic"
      ? "Semantic"
      : mode === "bm25"
        ? "BM25"
        : "Hybrid RRF";
  return rerank ? `${modeLabel} + Rerank` : `${modeLabel} (No Rerank)`;
}

export function EvaluationSetupPanel({
  documents,
  totalDocuments,
  isLoadingDocuments,
  documentsError,
  onRefreshDocuments,
  armA,
  armB,
  onChangeArmA,
  onChangeArmB,
  topK,
  onChangeTopK,
  selectedDocumentIds,
  onChangeSelectedDocumentIds,
  warmupEnabled,
  onChangeWarmupEnabled,
  includeQa,
  onChangeIncludeQa,
  queries,
  onAddQuery,
  onUpdateQueryText,
  onUpdateQueryLabels,
  onRemoveQuery,
  onImportSuite,
  onExportSuite,
  isRunning,
  hasRun,
  hasSetupChanged,
  onRun,
  onCancel,
  onClearResults,
}: EvaluationSetupPanelProps) {
  const [scopeOpen, setScopeOpen] = useState(false);
  const [expandedLabelQueryId, setExpandedLabelQueryId] = useState<
    string | null
  >(null);
  const [topKText, setTopKText] = useState<string>(String(topK));
  const [importError, setImportError] = useState<string | null>(null);
  const [importSuccess, setImportSuccess] = useState<string | null>(null);

  // Per-query page/chunk add form state (for the currently expanded label editor)
  const [newPageDocId, setNewPageDocId] = useState<string>("");
  const [newPageNumber, setNewPageNumber] = useState<string>("1");
  const [newPageGrade, setNewPageGrade] = useState<string>("1");
  const [pageLabelError, setPageLabelError] = useState<string | null>(null);
  const [newChunkId, setNewChunkId] = useState<string>("");
  const [newChunkGrade, setNewChunkGrade] = useState<string>("1");
  const [chunkLabelError, setChunkLabelError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const topKId = useId();
  const warmupId = useId();
  const includeQaId = useId();
  const armARerankId = useId();
  const armBRerankId = useId();
  const queryErrorPrefixId = useId();
  const pageErrorId = useId();
  const chunkErrorId = useId();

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

  useEffect(() => {
    if (indexedDocs.length === 0) {
      if (newPageDocId !== "") {
        setNewPageDocId("");
      }
      return;
    }
    const stillValid = indexedDocs.some((doc) => doc.id === newPageDocId);
    if (!stillValid && indexedDocs[0]) {
      setNewPageDocId(indexedDocs[0].id);
    }
  }, [indexedDocs, newPageDocId]);

  const indexedDocIdSet = useMemo(
    () => new Set(indexedDocs.map((d) => d.id)),
    [indexedDocs],
  );

  const selectedDocSet = useMemo(
    () => new Set(selectedDocumentIds),
    [selectedDocumentIds],
  );
  const docNameById = useMemo(
    () => new Map(documents.map((d) => [d.id, d.original_filename])),
    [documents],
  );

  const maxTopK = getEffectiveMaxTopK(armA, armB);
  const isTruncatedList = totalDocuments > documents.length;

  const validQueries = useMemo(
    () =>
      queries.filter(
        (q) =>
          q.query.trim().length > 0 &&
          q.query.trim().length <= API_LIMITS.maxQueryLength,
      ),
    [queries],
  );
  const hasTooLongQuery = useMemo(
    () => queries.some((q) => q.query.trim().length > API_LIMITS.maxQueryLength),
    [queries],
  );

  const validQueryCount = validQueries.length;
  const retrievalRequestCount = validQueryCount * 2;
  const qaRequestCount = includeQa ? validQueryCount * 2 : 0;
  const canRun =
    !isRunning &&
    validQueryCount >= 1 &&
    validQueryCount <= MAX_EVALUATION_QUERIES &&
    !hasTooLongQuery;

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

  const toggleScopeDoc = (docId: string) => {
    if (selectedDocSet.has(docId)) {
      onChangeSelectedDocumentIds(
        selectedDocumentIds.filter((id) => id !== docId),
      );
      return;
    }
    if (selectedDocumentIds.length >= API_LIMITS.maxQaDocumentIds) {
      return;
    }
    onChangeSelectedDocumentIds([...selectedDocumentIds, docId]);
  };

  const handleFileImport = async (
    event: React.ChangeEvent<HTMLInputElement>,
  ) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setImportError(null);
    setImportSuccess(null);

    if (file.size > MAX_IMPORT_SUITE_BYTES) {
      setImportError(
        `Suite file exceeds the maximum allowed size of ${Math.round(MAX_IMPORT_SUITE_BYTES / 1024)} KB.`,
      );
      return;
    }

    try {
      const text = await file.text();
      const parsed = parseEvaluationSuiteJson(text);
      onImportSuite(parsed);
      setImportSuccess(
        `Imported ${parsed.length} evaluation ${parsed.length === 1 ? "query" : "queries"}.`,
      );
    } catch (error) {
      setImportError(
        error instanceof Error
          ? error.message
          : "Unable to parse evaluation suite JSON.",
      );
    }
  };

  const renderArmCard = (
    arm: EvaluationArmConfig,
    onChange: (next: EvaluationArmConfig) => void,
    rerankCheckboxId: string,
    accentClass: string,
  ) => (
    <div className={`rounded-lg border p-3.5 ${accentClass}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <span className="text-xs font-semibold text-slate-900">
            Arm {arm.id}
          </span>
          <p className="text-[11px] text-slate-600">{arm.name}</p>
        </div>
        <StatusBadge
          label={formatArmLabel(arm.mode, arm.rerank)}
          tone={arm.id === "A" ? "neutral" : "accent"}
        />
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-3">
        <div
          role="group"
          aria-label={`Arm ${arm.id} retrieval mode`}
          className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5"
        >
          {MODE_OPTIONS.map((option) => {
            const selected = arm.mode === option.value;
            return (
              <button
                key={option.value}
                type="button"
                disabled={isRunning}
                aria-pressed={selected}
                onClick={() =>
                  onChange({
                    ...arm,
                    mode: option.value,
                    name: `${arm.id === "A" ? "Arm A" : "Arm B"} (${formatArmLabel(option.value, arm.rerank)})`,
                  })
                }
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none disabled:opacity-50 ${
                  selected
                    ? "bg-indigo-600 text-white shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {option.label}
              </button>
            );
          })}
        </div>

        <label
          htmlFor={rerankCheckboxId}
          className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-700 select-none"
        >
          <input
            id={rerankCheckboxId}
            type="checkbox"
            checked={arm.rerank}
            disabled={isRunning}
            onChange={(e) => {
              const rerank = e.target.checked;
              onChange({
                ...arm,
                rerank,
                name: `${arm.id === "A" ? "Arm A" : "Arm B"} (${formatArmLabel(arm.mode, rerank)})`,
              });
            }}
            className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
          />
          <span>Cross-Encoder Rerank</span>
        </label>
      </div>
    </div>
  );

  return (
    <section
      aria-label="Evaluation setup"
      className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs"
    >
      {/* Stale Setup Banner */}
      {hasRun && hasSetupChanged ? (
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
              Configuration or query suite changed — re-run evaluation to update
              results below.
            </span>
          </div>
          {canRun ? (
            <button
              type="button"
              onClick={onRun}
              className="rounded-md border border-amber-300 bg-white px-2.5 py-1 text-xs font-medium text-amber-900 hover:bg-amber-100/70"
            >
              Re-run Now
            </button>
          ) : null}
        </div>
      ) : null}

      {/* Section 1: Arm A vs Arm B Configuration */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              1. Retrieval Arms (A vs. B)
            </h2>
            <p className="text-xs text-slate-500">
              Both arms receive identical queries, document scope, and Top-K,
              executed sequentially with alternating arm order.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {EVALUATION_ARM_PRESETS.map((preset) => (
              <button
                key={preset.id}
                type="button"
                disabled={isRunning}
                title={preset.description}
                onClick={() => {
                  onChangeArmA({ ...preset.armA });
                  onChangeArmB({ ...preset.armB });
                }}
                className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          {renderArmCard(
            armA,
            onChangeArmA,
            armARerankId,
            "border-slate-200 bg-slate-50/70",
          )}
          {renderArmCard(
            armB,
            onChangeArmB,
            armBRerankId,
            "border-indigo-200 bg-indigo-50/40",
          )}
        </div>
      </div>

      {/* Section 2: Shared Retrieval Settings, Scope, Warm-Up, & Opt-in QA */}
      <div className="space-y-3 border-t border-slate-200 pt-4">
        <div className="flex flex-wrap items-center gap-4">
          {/* Top-K */}
          <div className="flex items-center gap-1.5">
            <SlidersHorizontal
              className="h-3.5 w-3.5 text-slate-400"
              aria-hidden="true"
            />
            <label
              htmlFor={topKId}
              className="text-xs font-medium text-slate-700"
            >
              Shared Top-K
            </label>
            <input
              id={topKId}
              type="text"
              inputMode="numeric"
              value={topKText}
              disabled={isRunning}
              onChange={(e) => handleTopKInput(e.target.value)}
              onBlur={handleTopKBlur}
              aria-describedby={`${topKId}-hint`}
              className="w-16 rounded-md border border-slate-200 bg-white px-2 py-1 text-xs font-medium text-slate-900 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 focus:outline-none disabled:opacity-50"
            />
            <span id={`${topKId}-hint`} className="text-[11px] text-slate-500">
              1–{maxTopK}
              {armA.rerank || armB.rerank ? " (capped for reranker)" : ""}
            </span>
          </div>

          {/* Document Scope Toggle */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isRunning}
              aria-expanded={scopeOpen}
              aria-controls="eval-document-scope-panel"
              onClick={() => setScopeOpen((prev) => !prev)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:bg-slate-100 disabled:opacity-50"
            >
              <Filter className="h-3.5 w-3.5 text-indigo-600" aria-hidden="true" />
              <span>
                Scope:{" "}
                {selectedDocumentIds.length === 0
                  ? "All indexed papers (corpus-wide)"
                  : `${selectedDocumentIds.length} selected ${selectedDocumentIds.length === 1 ? "paper" : "papers"}`}
              </span>
              {scopeOpen ? (
                <ChevronUp className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
              )}
            </button>

            {selectedDocumentIds.length > 0 ? (
              <button
                type="button"
                disabled={isRunning}
                onClick={() => onChangeSelectedDocumentIds([])}
                className="text-xs font-medium text-indigo-600 hover:text-indigo-700 disabled:opacity-50"
              >
                Reset to corpus-wide
              </button>
            ) : null}
          </div>

          {/* Warm-up Toggle */}
          <label
            htmlFor={warmupId}
            className="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-slate-700 select-none"
          >
            <input
              id={warmupId}
              type="checkbox"
              checked={warmupEnabled}
              disabled={isRunning}
              onChange={(e) => onChangeWarmupEnabled(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <Flame className="h-3.5 w-3.5 text-amber-500" aria-hidden="true" />
            <span>Warm up before timing (1 unmeasured call/arm)</span>
          </label>
        </div>

        {/* Cold-start disclosure when warm-up is disabled */}
        {!warmupEnabled ? (
          <p className="flex items-center gap-1.5 text-[11px] text-slate-500">
            <Info className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
            <span>
              Warm-up is off: initial requests may include cold-start overhead
              from lazy embedding, BM25 cache, or cross-encoder initialization.
            </span>
          </p>
        ) : null}

        {/* Opt-in End-to-End QA Comparison Toggle */}
        <div
          className={`rounded-lg border px-3.5 py-2.5 text-xs ${
            includeQa
              ? "border-amber-200 bg-amber-50/60 text-amber-950"
              : "border-slate-200 bg-slate-50/70 text-slate-700"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor={includeQaId}
              className="flex cursor-pointer items-center gap-2 font-medium select-none"
            >
              <input
                id={includeQaId}
                type="checkbox"
                checked={includeQa}
                disabled={isRunning}
                onChange={(e) => onChangeIncludeQa(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
              />
              <Sparkles
                className="h-3.5 w-3.5 text-indigo-600"
                aria-hidden="true"
              />
              <span>
                Include End-to-End Grounded QA Comparison (opt-in — invokes
                configured LLM API)
              </span>
            </label>
            <StatusBadge
              label={
                includeQa
                  ? `${qaRequestCount} LLM QA ${qaRequestCount === 1 ? "request" : "requests"}`
                  : "LLM-Free Retrieval Mode"
              }
              tone={includeQa ? "warning" : "success"}
            />
          </div>
          <p className="mt-1 pl-6 text-[11px] text-slate-600">
            {includeQa
              ? `Will run ${qaRequestCount} sequential QA requests (2 × ${validQueryCount} queries) via POST /api/v1/qa/ask in addition to retrieval evaluation, and enable optional manual human ratings.`
              : "Default mode performs LLM-free retrieval evaluation against your local backend, database, and retrieval models without calling external LLM APIs."}
          </p>
        </div>

        {/* Expandable Document Scope Panel */}
        {scopeOpen ? (
          <div
            id="eval-document-scope-panel"
            className="rounded-lg border border-slate-200 bg-slate-50/50 p-3.5"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold text-slate-800">
                Optional Document Scope (Indexed Papers Only)
              </p>
              <button
                type="button"
                onClick={onRefreshDocuments}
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
              <p className="mt-2 text-[11px] text-slate-600">
                Showing the latest {formatNumber(documents.length)} of{" "}
                {formatNumber(totalDocuments)} uploaded documents.
              </p>
            ) : null}

            {isLoadingDocuments && documents.length === 0 ? (
              <div className="flex items-center gap-2 py-3 text-xs text-slate-500">
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                <span>Loading documents…</span>
              </div>
            ) : documentsError ? (
              <div
                role="alert"
                className="mt-2 flex items-center justify-between gap-2 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
              >
                <span>{documentsError}</span>
                <button
                  type="button"
                  onClick={onRefreshDocuments}
                  className="font-medium underline"
                >
                  Retry
                </button>
              </div>
            ) : documents.length === 0 ? (
              <p className="mt-2 text-xs text-slate-600">
                No uploaded papers yet.{" "}
                <Link
                  to="/documents"
                  className="font-medium text-indigo-600 hover:text-indigo-700"
                >
                  Upload and index PDFs in Document Library
                </Link>
                .
              </p>
            ) : (
              <div className="mt-2 max-h-48 space-y-2 overflow-y-auto pr-1">
                {indexedDocs.map((doc) => {
                  const checked = selectedDocSet.has(doc.id);
                  return (
                    <label
                      key={doc.id}
                      className={`flex cursor-pointer items-center justify-between gap-2 rounded-md border px-2.5 py-1.5 text-xs ${
                        checked
                          ? "border-indigo-300 bg-indigo-50/70 text-slate-900"
                          : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                      }`}
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={isRunning}
                          onChange={() => toggleScopeDoc(doc.id)}
                          className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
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

                {unavailableDocs.map((doc) => {
                  const statusMeta = getDocumentStatusMeta(doc.status);
                  const indexingMeta = getIndexingStatusMeta(doc);
                  return (
                    <div
                      key={doc.id}
                      aria-disabled="true"
                      className="flex items-center justify-between gap-2 rounded-md border border-slate-100 bg-slate-100/70 px-2.5 py-1.5 text-xs text-slate-500"
                    >
                      <span className="flex min-w-0 items-center gap-2">
                        <input
                          type="checkbox"
                          checked={false}
                          disabled
                          aria-label={`${doc.original_filename} (unavailable)`}
                          className="h-3.5 w-3.5 rounded border-slate-200"
                        />
                        <span className="truncate">{doc.original_filename}</span>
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
            )}
          </div>
        ) : null}
      </div>

      {/* Section 3: Evaluation Query Suite Editor */}
      <div className="space-y-3 border-t border-slate-200 pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              2. Evaluation Query Suite ({queries.length} /{" "}
              {MAX_EVALUATION_QUERIES})
            </h2>
            <p className="text-xs text-slate-500">
              Add queries and optional ground-truth relevance labels (Document
              recommended, Page, or Chunk). You can also mark retrieved hits
              relevant after running.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              aria-label="Import evaluation suite JSON file"
              onChange={(e) => void handleFileImport(e)}
              className="hidden"
            />
            <button
              type="button"
              disabled={isRunning}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Import Suite JSON</span>
            </button>
            <button
              type="button"
              disabled={validQueryCount === 0}
              onClick={onExportSuite}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Export Suite JSON</span>
            </button>
            <button
              type="button"
              disabled={isRunning || queries.length >= MAX_EVALUATION_QUERIES}
              onClick={() => onAddQuery()}
              className="inline-flex items-center gap-1 rounded-md border border-indigo-200 bg-indigo-50 px-2.5 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Add Query</span>
            </button>
          </div>
        </div>

        {importError ? (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
          >
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{importError}</span>
          </div>
        ) : null}

        {importSuccess ? (
          <div
            role="status"
            className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800"
          >
            {importSuccess}
          </div>
        ) : null}

        <div className="space-y-2.5">
          {queries.map((item, idx) => {
            const isExpanded = expandedLabelQueryId === item.id;
            const docCount = item.relevance.documents.length;
            const pageCount = item.relevance.pages.length;
            const chunkCount = item.relevance.chunks.length;
            const totalLabels = docCount + pageCount + chunkCount;
            const isTooLong = item.query.trim().length > API_LIMITS.maxQueryLength;
            const queryErrorId = `${queryErrorPrefixId}-${item.id}`;
            const orphanedDocLabels = item.relevance.documents.filter(
              (d) => !indexedDocIdSet.has(d.documentId),
            );

            return (
              <div
                key={item.id}
                className="rounded-lg border border-slate-200 bg-slate-50/50 p-3"
              >
                <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                  <span className="shrink-0 font-mono text-xs font-semibold text-slate-500">
                    Q{idx + 1}
                  </span>
                  <input
                    type="text"
                    value={item.query}
                    disabled={isRunning}
                    aria-label={`Evaluation query ${idx + 1}`}
                    aria-invalid={isTooLong ? true : undefined}
                    aria-describedby={isTooLong ? queryErrorId : undefined}
                    placeholder="Enter a scientific search query to compare Arm A vs. Arm B…"
                    onChange={(e) => onUpdateQueryText(item.id, e.target.value)}
                    className="min-w-0 flex-1 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none disabled:bg-slate-100"
                  />

                  <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      disabled={isRunning}
                      aria-expanded={isExpanded}
                      onClick={() => {
                        setPageLabelError(null);
                        setChunkLabelError(null);
                        setExpandedLabelQueryId(isExpanded ? null : item.id);
                      }}
                      className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1.5 text-[11px] font-medium transition-colors disabled:opacity-50 ${
                        totalLabels > 0
                          ? "border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100"
                          : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                      }`}
                    >
                      <Tag className="h-3 w-3" aria-hidden="true" />
                      <span>
                        Labels ({docCount}D / {pageCount}P / {chunkCount}C)
                      </span>
                    </button>

                    <button
                      type="button"
                      disabled={isRunning || queries.length <= 1}
                      aria-label={`Remove query ${idx + 1}`}
                      onClick={() => onRemoveQuery(item.id)}
                      className="inline-flex items-center rounded-md border border-slate-200 bg-white p-1.5 text-slate-500 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-40"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </div>

                {isTooLong ? (
                  <p
                    id={queryErrorId}
                    role="alert"
                    className="mt-1.5 text-xs text-rose-700"
                  >
                    Query exceeds maximum length of {API_LIMITS.maxQueryLength}{" "}
                    characters.
                  </p>
                ) : null}

                {/* Expanded Ground-Truth Label Editor */}
                {isExpanded ? (
                  <div className="mt-3 space-y-3 border-t border-slate-200 pt-3 text-xs">
                    <p className="text-[11px] text-slate-600">
                      Each granularity is evaluated independently (document,
                      page, and chunk labels are never mixed).
                    </p>

                    {/* 1. Document-level relevance (Recommended) */}
                    <div className="space-y-1.5">
                      <p className="text-[11px] font-semibold text-slate-800">
                        Relevant Documents (Recommended)
                      </p>
                      {indexedDocs.length === 0 ? (
                        <p className="text-[11px] text-slate-500">
                          No indexed documents loaded yet.
                        </p>
                      ) : (
                        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                          {indexedDocs.map((doc) => {
                            const existing = item.relevance.documents.find(
                              (d) => d.documentId === doc.id,
                            );
                            return (
                              <div
                                key={doc.id}
                                className="flex items-center justify-between gap-2 rounded border border-slate-200 bg-white px-2.5 py-1.5"
                              >
                                <label className="flex min-w-0 cursor-pointer items-center gap-2">
                                  <input
                                    type="checkbox"
                                    checked={Boolean(existing)}
                                    onChange={(e) => {
                                      const checked = e.target.checked;
                                      onUpdateQueryLabels(item.id, (prev) => ({
                                        ...prev,
                                        documents: checked
                                          ? [
                                              ...prev.documents.filter(
                                                (d) => d.documentId !== doc.id,
                                              ),
                                              { documentId: doc.id, grade: 1 },
                                            ]
                                          : prev.documents.filter(
                                              (d) => d.documentId !== doc.id,
                                            ),
                                      }));
                                    }}
                                    className="h-3.5 w-3.5 rounded border-slate-300 text-indigo-600"
                                  />
                                  <span
                                    className="truncate text-slate-800"
                                    title={doc.original_filename}
                                  >
                                    {doc.original_filename}
                                  </span>
                                </label>
                                {existing ? (
                                  <select
                                    aria-label={`Relevance grade for ${doc.original_filename}`}
                                    value={existing.grade}
                                    onChange={(e) => {
                                      const grade = Number.parseInt(
                                        e.target.value,
                                        10,
                                      );
                                      onUpdateQueryLabels(item.id, (prev) => ({
                                        ...prev,
                                        documents: prev.documents.map((d) =>
                                          d.documentId === doc.id
                                            ? { ...d, grade }
                                            : d,
                                        ),
                                      }));
                                    }}
                                    className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-[11px]"
                                  >
                                    <option value={1}>Grade 1</option>
                                    <option value={2}>Grade 2</option>
                                    <option value={3}>Grade 3</option>
                                  </select>
                                ) : null}
                              </div>
                            );
                          })}
                        </div>
                      )}

                      {orphanedDocLabels.length > 0 ? (
                        <div className="mt-2 space-y-1.5 rounded-md border border-amber-200 bg-amber-50/50 p-2.5">
                          <p className="text-[11px] font-medium text-amber-900">
                            Preserved Document Labels Not in Loaded Indexed List
                            ({orphanedDocLabels.length})
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            {orphanedDocLabels.map((docLabel) => (
                              <span
                                key={docLabel.documentId}
                                className="inline-flex items-center gap-1.5 rounded bg-white px-2 py-0.5 text-[11px] text-slate-700 ring-1 ring-amber-200"
                              >
                                <span
                                  className="font-mono"
                                  title={docLabel.documentId}
                                >
                                  {docNameById.get(docLabel.documentId) ??
                                    docLabel.documentId}{" "}
                                  (G{docLabel.grade})
                                </span>
                                <button
                                  type="button"
                                  aria-label={`Remove document label ${docLabel.documentId}`}
                                  onClick={() =>
                                    onUpdateQueryLabels(item.id, (prev) => ({
                                      ...prev,
                                      documents: prev.documents.filter(
                                        (d) =>
                                          d.documentId !== docLabel.documentId,
                                      ),
                                    }))
                                  }
                                  className="text-slate-400 hover:text-rose-600"
                                >
                                  ×
                                </button>
                              </span>
                            ))}
                          </div>
                        </div>
                      ) : null}
                    </div>

                    {/* 2. Page-level relevance */}
                    <div className="space-y-1.5">
                      <p className="text-[11px] font-semibold text-slate-800">
                        Relevant Pages (Document + Page Number)
                      </p>
                      <div className="flex flex-wrap items-center gap-2">
                        <select
                          aria-label="Page label document"
                          value={newPageDocId}
                          onChange={(e) => {
                            setNewPageDocId(e.target.value);
                            if (pageLabelError) setPageLabelError(null);
                          }}
                          className="max-w-xs rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                        >
                          {indexedDocs.map((doc) => (
                            <option key={doc.id} value={doc.id}>
                              {doc.original_filename}
                            </option>
                          ))}
                        </select>
                        <input
                          type="text"
                          inputMode="numeric"
                          value={newPageNumber}
                          aria-label="Relevant page number"
                          aria-invalid={pageLabelError ? true : undefined}
                          aria-describedby={
                            pageLabelError ? pageErrorId : undefined
                          }
                          onChange={(e) => {
                            setNewPageNumber(e.target.value);
                            if (pageLabelError) setPageLabelError(null);
                          }}
                          className="w-20 rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                          placeholder="Page #"
                        />
                        <select
                          aria-label="Page label grade"
                          value={newPageGrade}
                          onChange={(e) => setNewPageGrade(e.target.value)}
                          className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                        >
                          <option value="1">Grade 1</option>
                          <option value="2">Grade 2</option>
                          <option value="3">Grade 3</option>
                        </select>
                        <button
                          type="button"
                          disabled={!newPageDocId}
                          onClick={() => {
                            const pageNumber =
                              parseSafePageNumberInput(newPageNumber);
                            if (pageNumber === null) {
                              setPageLabelError(
                                "Page number must be a safe positive integer (>= 1).",
                              );
                              return;
                            }
                            const grade = Number.parseInt(newPageGrade, 10) || 1;
                            if (!newPageDocId) {
                              setPageLabelError(
                                "Select an indexed document first.",
                              );
                              return;
                            }
                            setPageLabelError(null);
                            onUpdateQueryLabels(item.id, (prev) => ({
                              ...prev,
                              pages: [
                                ...prev.pages.filter(
                                  (p) =>
                                    !(
                                      p.documentId === newPageDocId &&
                                      p.pageNumber === pageNumber
                                    ),
                                ),
                                {
                                  documentId: newPageDocId,
                                  pageNumber,
                                  grade,
                                },
                              ],
                            }));
                          }}
                          className="rounded border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                        >
                          Add Page Label
                        </button>
                      </div>
                      {pageLabelError ? (
                        <p
                          id={pageErrorId}
                          role="alert"
                          className="text-[11px] text-rose-700"
                        >
                          {pageLabelError}
                        </p>
                      ) : null}
                      {item.relevance.pages.length > 0 ? (
                        <div className="flex flex-wrap gap-1.5">
                          {item.relevance.pages.map((p) => (
                            <span
                              key={`${p.documentId}-p${p.pageNumber}`}
                              className="inline-flex items-center gap-1 rounded bg-white px-2 py-0.5 text-[11px] ring-1 ring-slate-200"
                            >
                              <span>
                                {docNameById.get(p.documentId) ??
                                  p.documentId.slice(0, 8)}{" "}
                                p.{p.pageNumber} (G{p.grade})
                              </span>
                              <button
                                type="button"
                                aria-label={`Remove page label ${p.pageNumber}`}
                                onClick={() =>
                                  onUpdateQueryLabels(item.id, (prev) => ({
                                    ...prev,
                                    pages: prev.pages.filter(
                                      (entry) =>
                                        !(
                                          entry.documentId === p.documentId &&
                                          entry.pageNumber === p.pageNumber
                                        ),
                                    ),
                                  }))
                                }
                                className="text-slate-400 hover:text-rose-600"
                              >
                                ×
                              </button>
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </div>

                    {/* 3. Chunk-level relevance (Optional) */}
                    <div className="space-y-1.5">
                      <p className="text-[11px] font-semibold text-slate-800">
                        Relevant Chunk IDs (Optional — also toggleable directly
                        on retrieved hits)
                      </p>
                      <p className="text-[11px] text-slate-500">
                        Re-indexing a document generates new chunk IDs and
                        invalidates existing chunk-level labels. Document and
                        page labels are not affected by chunk-ID regeneration.
                      </p>
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          type="text"
                          value={newChunkId}
                          aria-label="Relevant chunk ID"
                          aria-invalid={chunkLabelError ? true : undefined}
                          aria-describedby={
                            chunkLabelError ? chunkErrorId : undefined
                          }
                          onChange={(e) => {
                            setNewChunkId(e.target.value);
                            if (chunkLabelError) setChunkLabelError(null);
                          }}
                          placeholder="Chunk UUID"
                          className="w-64 rounded border border-slate-300 bg-white px-2 py-1 font-mono text-xs"
                        />
                        <select
                          aria-label="Chunk label grade"
                          value={newChunkGrade}
                          onChange={(e) => setNewChunkGrade(e.target.value)}
                          className="rounded border border-slate-300 bg-white px-2 py-1 text-xs"
                        >
                          <option value="1">Grade 1</option>
                          <option value="2">Grade 2</option>
                          <option value="3">Grade 3</option>
                        </select>
                        <button
                          type="button"
                          disabled={!newChunkId.trim()}
                          onClick={() => {
                            const cleaned = newChunkId.trim();
                            if (!isValidUuid(cleaned)) {
                              setChunkLabelError(
                                "Chunk ID must be a valid UUID.",
                              );
                              return;
                            }
                            const normalized = cleaned.toLowerCase();
                            const grade =
                              Number.parseInt(newChunkGrade, 10) || 1;
                            setChunkLabelError(null);
                            onUpdateQueryLabels(item.id, (prev) => ({
                              ...prev,
                              chunks: [
                                ...prev.chunks.filter(
                                  (c) => c.chunkId !== normalized,
                                ),
                                { chunkId: normalized, grade },
                              ],
                            }));
                            setNewChunkId("");
                          }}
                          className="rounded border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100 disabled:opacity-50"
                        >
                          Add Chunk Label
                        </button>
                      </div>
                      {chunkLabelError ? (
                        <p
                          id={chunkErrorId}
                          role="alert"
                          className="text-[11px] text-rose-700"
                        >
                          {chunkLabelError}
                        </p>
                      ) : null}
                      {item.relevance.chunks.length > 0 ? (
                        <div className="flex flex-wrap gap-1.5">
                          {item.relevance.chunks.map((c) => (
                            <span
                              key={c.chunkId}
                              className="inline-flex items-center gap-1 rounded bg-white px-2 py-0.5 font-mono text-[11px] ring-1 ring-slate-200"
                            >
                              <span>
                                {c.chunkId.slice(0, 12)} (G{c.grade})
                              </span>
                              <button
                                type="button"
                                aria-label={`Remove chunk label ${c.chunkId}`}
                                onClick={() =>
                                  onUpdateQueryLabels(item.id, (prev) => ({
                                    ...prev,
                                    chunks: prev.chunks.filter(
                                      (entry) => entry.chunkId !== c.chunkId,
                                    ),
                                  }))
                                }
                                className="text-slate-400 hover:text-rose-600"
                              >
                                ×
                              </button>
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  </div>
                ) : null}
              </div>
            );
          })}
        </div>
      </div>

      {/* Footer: Exact Request Count & Execution Controls */}
      <div className="flex flex-col gap-3 border-t border-slate-200 pt-4 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
        <p className="text-xs text-slate-600" data-testid="evaluation-cost-summary">
          {validQueryCount === 0 ? (
            <span className="text-slate-500">
              Enter at least 1 non-empty query to run evaluation.
            </span>
          ) : (
            <>
              <span className="font-semibold text-slate-900">
                Runs {formatNumber(retrievalRequestCount)} retrieval{" "}
                {retrievalRequestCount === 1 ? "request" : "requests"}
                {includeQa
                  ? ` + ${formatNumber(qaRequestCount)} LLM QA ${qaRequestCount === 1 ? "request" : "requests"}`
                  : ""}
              </span>{" "}
              <span className="text-slate-500">
                (sequential, alternating arm order
                {warmupEnabled ? " + 2 unmeasured warm-up calls" : ""}
                {!includeQa ? " · LLM-free retrieval evaluation" : ""})
              </span>
            </>
          )}
        </p>

        <div className="flex flex-wrap items-center gap-2">
          {isRunning ? (
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <Square className="h-3 w-3 fill-current" aria-hidden="true" />
              <span>Cancel Run</span>
            </button>
          ) : null}

          {hasRun ? (
            <button
              type="button"
              onClick={onClearResults}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Clear Results</span>
            </button>
          ) : null}

          <button
            type="button"
            disabled={!canRun}
            onClick={onRun}
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white shadow-2xs transition-colors hover:bg-indigo-700 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 focus-visible:outline-none disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isRunning ? (
              <>
                <Loader2
                  className="h-3.5 w-3.5 animate-spin"
                  aria-hidden="true"
                />
                <span>Running Evaluation…</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 fill-current" aria-hidden="true" />
                <span>{hasRun ? "Re-run Evaluation" : "Run Evaluation"}</span>
              </>
            )}
          </button>
        </div>
      </div>
    </section>
  );
}
