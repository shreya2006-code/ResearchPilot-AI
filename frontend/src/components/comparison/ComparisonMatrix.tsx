import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  FileText,
  Layers,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Square,
} from "lucide-react";
import type { AnswerStatus } from "../../types/api";
import {
  getCitedPapersForRun,
  makeCellKey,
  type ComparisonCellState,
  type ComparisonRunSnapshot,
  type DimensionSynthesisState,
} from "../../utils/comparison";
import { formatNumber, formatShortDate } from "../../utils/format";
import { CitationText } from "../chat/CitationText";
import { StatusBadge, type StatusTone } from "../common/StatusBadge";

export interface ActiveEvidenceSelection {
  kind: "cell" | "synthesis";
  key: string;
}

export interface ComparisonMatrixProps {
  run: ComparisonRunSnapshot;
  cells: Readonly<Record<string, ComparisonCellState>>;
  syntheses: Readonly<Record<string, DimensionSynthesisState>>;
  isRunning: boolean;
  canCancel?: boolean;
  isDesktopEvidenceOpen: boolean;
  activeEvidence: ActiveEvidenceSelection | null;
  highlightedLabel: string | null;
  onCancelRun: () => void;
  onRetryCell: (paperId: string, dimensionId: string) => void;
  onSelectCellCitation: (cellKey: string, sourceLabel: string) => void;
  onInspectCell: (cellKey: string) => void;
  onSynthesizeDimension: (dimensionId: string) => void;
  onCancelSynthesis: (dimensionId: string) => void;
  onSelectSynthesisCitation: (dimensionId: string, sourceLabel: string) => void;
  onInspectSynthesis: (dimensionId: string) => void;
}

function getAnswerStatusMeta(status: AnswerStatus): {
  label: string;
  tone: StatusTone;
} {
  switch (status) {
    case "answered":
      return { label: "Grounded Answer", tone: "success" };
    case "partial":
      return { label: "Partial Evidence", tone: "warning" };
    case "insufficient_evidence":
      return { label: "Insufficient Evidence", tone: "neutral" };
  }
}

function getPaperGridColumnsClass(
  paperCount: number,
  isDesktopEvidenceOpen: boolean,
): string {
  if (paperCount <= 2) {
    return "grid-cols-1 lg:grid-cols-2";
  }
  if (paperCount === 3) {
    return isDesktopEvidenceOpen
      ? "grid-cols-1 md:grid-cols-2"
      : "grid-cols-1 lg:grid-cols-3";
  }
  return isDesktopEvidenceOpen
    ? "grid-cols-1 md:grid-cols-2"
    : "grid-cols-1 md:grid-cols-2 xl:grid-cols-4";
}

export function ComparisonMatrix({
  run,
  cells,
  syntheses,
  isRunning,
  canCancel = isRunning,
  isDesktopEvidenceOpen,
  activeEvidence,
  highlightedLabel,
  onCancelRun,
  onRetryCell,
  onSelectCellCitation,
  onInspectCell,
  onSynthesizeDimension,
  onCancelSynthesis,
  onSelectSynthesisCitation,
  onInspectSynthesis,
}: ComparisonMatrixProps) {
  const totalCells = run.papers.length * run.dimensions.length;
  let completedCells = 0;
  let answeredCount = 0;
  let partialCount = 0;
  let insufficientCount = 0;
  let errorCount = 0;
  let cancelledCount = 0;

  for (const dimension of run.dimensions) {
    for (const paper of run.papers) {
      const cell = cells[makeCellKey(paper.id, dimension.id)];
      if (!cell || cell.status === "queued" || cell.status === "loading") {
        continue;
      }
      completedCells += 1;
      if (cell.status === "success") {
        if (cell.response.status === "answered") answeredCount += 1;
        else if (cell.response.status === "partial") partialCount += 1;
        else insufficientCount += 1;
      } else if (cell.status === "error") {
        errorCount += 1;
      } else if (cell.status === "cancelled") {
        cancelledCount += 1;
      }
    }
  }

  const progressPct =
    totalCells > 0 ? Math.round((completedCells / totalCells) * 100) : 0;
  const gridColsClass = getPaperGridColumnsClass(
    run.papers.length,
    isDesktopEvidenceOpen,
  );

  return (
    <div className="space-y-5">
      {/* Run Progress & Summary Header */}
      <section
        aria-label="Comparison progress and summary"
        className="rounded-xl border border-slate-200 bg-white px-4 py-3.5 shadow-2xs"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-sm font-semibold text-slate-900">
                Comparison Results
              </h2>
              <StatusBadge
                label={
                  isRunning
                    ? `Running (${completedCells}/${totalCells})`
                    : cancelledCount > 0 && completedCells === totalCells
                      ? "Partially Cancelled"
                      : errorCount > 0
                        ? "Completed with Errors"
                        : "Complete"
                }
                tone={
                  isRunning
                    ? "accent"
                    : errorCount > 0
                      ? "warning"
                      : cancelledCount > 0
                        ? "neutral"
                        : "success"
                }
              />
            </div>
            <p className="text-xs text-slate-500">
              {run.papers.length} papers × {run.dimensions.length}{" "}
              {run.dimensions.length === 1 ? "dimension" : "dimensions"} · Mode:{" "}
              {run.config.mode}
              {run.config.rerank ? " + rerank" : ""} · Top-K {run.config.topK}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
            <span>
              {completedCells} / {totalCells} queries resolved
            </span>
            {canCancel ? (
              <button
                type="button"
                onClick={onCancelRun}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                <span>Cancel</span>
              </button>
            ) : null}
          </div>
        </div>

        {/* Progress Bar */}
        <div
          className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-100"
          role="progressbar"
          aria-label="Comparison completion progress"
          aria-valuemin={0}
          aria-valuemax={totalCells}
          aria-valuenow={completedCells}
        >
          <div
            className="h-full rounded-full bg-indigo-600 transition-all duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>

        {/* Breakdown Pills */}
        {completedCells > 0 ? (
          <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[11px] text-slate-600">
            {answeredCount > 0 ? (
              <span className="rounded bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
                {answeredCount} grounded
              </span>
            ) : null}
            {partialCount > 0 ? (
              <span className="rounded bg-amber-50 px-2 py-0.5 font-medium text-amber-800">
                {partialCount} partial
              </span>
            ) : null}
            {insufficientCount > 0 ? (
              <span className="rounded bg-slate-100 px-2 py-0.5 font-medium text-slate-700">
                {insufficientCount} insufficient evidence
              </span>
            ) : null}
            {errorCount > 0 ? (
              <span className="rounded bg-rose-50 px-2 py-0.5 font-medium text-rose-700">
                {errorCount} failed
              </span>
            ) : null}
            {cancelledCount > 0 ? (
              <span className="rounded bg-slate-100 px-2 py-0.5 font-medium text-slate-600">
                {cancelledCount} cancelled
              </span>
            ) : null}
          </div>
        ) : null}
      </section>

      {/* Frozen Paper Metadata Overview */}
      <section
        aria-label="Compared papers metadata"
        className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
      >
        <div className="flex items-center gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5">
          <Layers className="h-4 w-4 text-indigo-600" aria-hidden="true" />
          <h3 className="text-xs font-semibold tracking-wide text-slate-800 uppercase">
            Compared Papers Metadata
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50/40 text-[11px] font-semibold tracking-wide text-slate-500 uppercase">
              <tr>
                <th scope="col" className="px-4 py-2.5">
                  Paper
                </th>
                <th scope="col" className="px-4 py-2.5">
                  Pages
                </th>
                <th scope="col" className="px-4 py-2.5">
                  Chunks
                </th>
                <th scope="col" className="px-4 py-2.5">
                  Tokens
                </th>
                <th scope="col" className="px-4 py-2.5">
                  Embedding Model
                </th>
                <th scope="col" className="px-4 py-2.5">
                  Uploaded
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-slate-700">
              {run.papers.map((paper) => (
                <tr key={paper.id}>
                  <td className="max-w-[16rem] px-4 py-2.5 font-medium text-slate-900">
                    <span
                      className="flex items-center gap-1.5 truncate"
                      title={paper.original_filename}
                    >
                      <FileText
                        className="h-3.5 w-3.5 shrink-0 text-slate-400"
                        aria-hidden="true"
                      />
                      <span className="truncate">{paper.original_filename}</span>
                    </span>
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5">
                    {paper.page_count != null
                      ? formatNumber(paper.page_count)
                      : "—"}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5">
                    {formatNumber(paper.chunk_count)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5">
                    {formatNumber(paper.total_tokens)}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono text-[11px] text-slate-600">
                    {paper.embedding_model ?? "—"}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 text-slate-500">
                    {formatShortDate(paper.created_at)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Dimension Rows with Side-by-Side Paper Columns (Single DOM Tree) */}
      <div className="space-y-5">
        {run.dimensions.map((dimension) => {
          const synthesis: DimensionSynthesisState = syntheses[dimension.id] ?? {
            status: "idle",
          };
          const isSynthesisActive =
            activeEvidence?.kind === "synthesis" &&
            activeEvidence.key === dimension.id;

          return (
            <section
              key={dimension.id}
              aria-label={`Comparison dimension: ${dimension.label}`}
              className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
            >
              {/* Dimension Header */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/80 px-4 py-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-sm font-semibold text-slate-900">
                      {dimension.label}
                    </h3>
                    {dimension.isCustom ? (
                      <StatusBadge label="Custom Dimension" tone="accent" />
                    ) : null}
                  </div>
                  <p className="mt-0.5 text-xs text-slate-500">
                    {dimension.description}
                  </p>
                </div>

                <div className="flex shrink-0 items-center gap-2">
                  {synthesis.status === "queued" ||
                  synthesis.status === "loading" ? (
                    <button
                      type="button"
                      onClick={() => onCancelSynthesis(dimension.id)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
                    >
                      <Square
                        className="h-3 w-3 fill-current"
                        aria-hidden="true"
                      />
                      <span>Cancel Synthesis</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => onSynthesizeDimension(dimension.id)}
                      aria-label={`Synthesize across papers for ${dimension.label}`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 transition-colors hover:bg-indigo-100 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none"
                    >
                      <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>
                        {synthesis.status === "success"
                          ? "Re-synthesize Across Papers"
                          : "Synthesize Across Papers"}
                      </span>
                    </button>
                  )}
                </div>
              </div>

              {/* Paper Cells Grid */}
              <div className={`grid gap-4 p-4 ${gridColsClass}`}>
                {run.papers.map((paper) => {
                  const cellKey = makeCellKey(paper.id, dimension.id);
                  const cell: ComparisonCellState = cells[cellKey] ?? {
                    status: "queued",
                  };
                  const isActiveCell =
                    activeEvidence?.kind === "cell" &&
                    activeEvidence.key === cellKey;

                  const isInsufficient =
                    cell.status === "success" &&
                    cell.response.status === "insufficient_evidence";
                  const isPartial =
                    cell.status === "success" &&
                    cell.response.status === "partial";
                  const statusMeta =
                    cell.status === "success"
                      ? getAnswerStatusMeta(cell.response.status)
                      : null;

                  return (
                    <article
                      key={cellKey}
                      aria-label={`${dimension.label} — ${paper.original_filename}`}
                      className={`flex flex-col rounded-lg border p-3.5 transition-colors ${
                        isInsufficient
                          ? "border-dashed border-amber-300 bg-amber-50/30"
                          : isActiveCell
                            ? "border-indigo-300 bg-white ring-1 ring-indigo-300/80"
                            : "border-slate-200 bg-white"
                      }`}
                    >
                      {/* Cell Header */}
                      <div className="mb-2.5 flex items-start justify-between gap-2 border-b border-slate-100 pb-2">
                        <div className="min-w-0">
                          <p
                            className="truncate text-xs font-semibold text-slate-900"
                            title={paper.original_filename}
                          >
                            {paper.original_filename}
                          </p>
                        </div>
                        {cell.status === "queued" ? (
                          <StatusBadge label="Queued" tone="neutral" />
                        ) : cell.status === "loading" ? (
                          <StatusBadge label="Analyzing" tone="accent" />
                        ) : cell.status === "error" ? (
                          <StatusBadge label="Error" tone="error" />
                        ) : cell.status === "cancelled" ? (
                          <StatusBadge label="Cancelled" tone="neutral" />
                        ) : statusMeta ? (
                          <StatusBadge
                            label={statusMeta.label}
                            tone={statusMeta.tone}
                          />
                        ) : null}
                      </div>

                      {/* Cell Content */}
                      <div className="flex-1">
                        {cell.status === "queued" ? (
                          <div className="py-4 text-xs text-slate-500">
                            Waiting in queue…
                          </div>
                        ) : cell.status === "loading" ? (
                          <div
                            role="status"
                            aria-label={`Loading ${dimension.label} for ${paper.original_filename}`}
                            className="space-y-2 py-2"
                          >
                            <div className="flex items-center gap-2 text-xs text-indigo-700">
                              <Loader2
                                className="h-3.5 w-3.5 animate-spin"
                                aria-hidden="true"
                              />
                              <span>Retrieving grounded passages…</span>
                            </div>
                            <div className="h-3 w-full animate-pulse rounded bg-slate-100" />
                            <div className="h-3 w-5/6 animate-pulse rounded bg-slate-100" />
                            <div className="h-3 w-2/3 animate-pulse rounded bg-slate-100" />
                          </div>
                        ) : cell.status === "error" ? (
                          <div
                            role="alert"
                            className="space-y-2.5 rounded-md border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800"
                          >
                            <div className="flex items-start gap-2">
                              <AlertCircle
                                className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-600"
                                aria-hidden="true"
                              />
                              <p className="leading-relaxed">
                                {cell.errorMessage}
                              </p>
                            </div>
                            <button
                              type="button"
                              onClick={() => onRetryCell(paper.id, dimension.id)}
                              aria-label={`Retry ${paper.original_filename} — ${dimension.label}`}
                              className="inline-flex items-center gap-1 rounded-md border border-rose-300 bg-white px-2.5 py-1 text-xs font-medium text-rose-800 hover:bg-rose-100/70"
                            >
                              <RefreshCw
                                className="h-3 w-3"
                                aria-hidden="true"
                              />
                              <span>Retry Cell</span>
                            </button>
                          </div>
                        ) : cell.status === "cancelled" ? (
                          <div
                            role="status"
                            className="space-y-2.5 rounded-md border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600"
                          >
                            <p>Query cancelled before completion.</p>
                            <button
                              type="button"
                              onClick={() => onRetryCell(paper.id, dimension.id)}
                              aria-label={`Retry ${paper.original_filename} — ${dimension.label}`}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                            >
                              <RefreshCw
                                className="h-3 w-3"
                                aria-hidden="true"
                              />
                              <span>Retry Cell</span>
                            </button>
                          </div>
                        ) : (
                          <div className="space-y-2.5">
                            {isPartial ? (
                              <div className="flex items-start gap-1.5 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                                <AlertTriangle
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600"
                                  aria-hidden="true"
                                />
                                <span>
                                  Partial evidence in retrieved passages for
                                  this paper.
                                </span>
                              </div>
                            ) : null}

                            {isInsufficient ? (
                              <div className="flex items-start gap-1.5 text-xs font-medium text-amber-900">
                                <ShieldAlert
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600"
                                  aria-hidden="true"
                                />
                                <span>
                                  Insufficient verified evidence found in this
                                  paper for this dimension.
                                </span>
                              </div>
                            ) : null}

                            <CitationText
                              answer={cell.response.answer}
                              citations={cell.response.citations}
                              activeCitationLabel={
                                isActiveCell ? highlightedLabel : null
                              }
                              onSelectCitation={(label) =>
                                onSelectCellCitation(cellKey, label)
                              }
                            />
                          </div>
                        )}
                      </div>

                      {/* Cell Footer */}
                      {cell.status === "success" ? (
                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500">
                          <span>
                            {cell.response.citations.length}{" "}
                            {cell.response.citations.length === 1
                              ? "citation"
                              : "citations"}{" "}
                            · {formatNumber(cell.response.context_chunk_count)}{" "}
                            chunks
                          </span>
                          <button
                            type="button"
                            onClick={() => onInspectCell(cellKey)}
                            aria-label={`Inspect evidence for ${paper.original_filename} — ${dimension.label}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                          >
                            <BookOpen
                              className="h-3 w-3 text-indigo-600"
                              aria-hidden="true"
                            />
                            <span>
                              Inspect Evidence ({cell.response.citations.length})
                            </span>
                          </button>
                        </div>
                      ) : null}
                    </article>
                  );
                })}
              </div>

              {/* Optional On-Demand Cross-Paper Synthesis Block */}
              {synthesis.status !== "idle" ? (
                <div className="border-t border-indigo-100 bg-indigo-50/35 px-4 py-3.5">
                  <article
                    aria-label={`Cross-paper synthesis — ${dimension.label}`}
                    className={`rounded-lg border-l-4 border-indigo-500 bg-white p-4 shadow-2xs ring-1 ${
                      isSynthesisActive
                        ? "ring-indigo-400"
                        : "ring-indigo-200/80"
                    }`}
                  >
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <Sparkles
                          className="h-4 w-4 text-indigo-600"
                          aria-hidden="true"
                        />
                        <span className="text-xs font-semibold text-indigo-950">
                          Cross-Paper Synthesis · {dimension.label}
                        </span>
                        <StatusBadge
                          label="Multi-Paper Query"
                          tone="accent"
                        />
                        {synthesis.status === "success" ? (
                          <StatusBadge
                            label={
                              getAnswerStatusMeta(synthesis.response.status)
                                .label
                            }
                            tone={
                              getAnswerStatusMeta(synthesis.response.status)
                                .tone
                            }
                          />
                        ) : null}
                      </div>

                      {synthesis.status === "success" ? (
                        <button
                          type="button"
                          onClick={() => onInspectSynthesis(dimension.id)}
                          aria-label={`Inspect synthesis evidence for ${dimension.label}`}
                          className="inline-flex items-center gap-1 rounded-md border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-[11px] font-medium text-indigo-700 hover:bg-indigo-100"
                        >
                          <BookOpen className="h-3 w-3" aria-hidden="true" />
                          <span>
                            Inspect Evidence (
                            {synthesis.response.citations.length})
                          </span>
                        </button>
                      ) : null}
                    </div>

                    {synthesis.status === "queued" ? (
                      <div
                        role="status"
                        className="flex items-center gap-2 py-2 text-xs text-slate-600"
                      >
                        <Loader2
                          className="h-3.5 w-3.5 animate-spin text-indigo-600"
                          aria-hidden="true"
                        />
                        <span>
                          Queued for cross-paper synthesis (waiting for
                          concurrency slot)…
                        </span>
                      </div>
                    ) : synthesis.status === "loading" ? (
                      <div
                        role="status"
                        className="flex items-center gap-2 py-2 text-xs text-indigo-700"
                      >
                        <Loader2
                          className="h-3.5 w-3.5 animate-spin"
                          aria-hidden="true"
                        />
                        <span>
                          Retrieving passages across {run.papers.length} papers
                          and synthesizing comparison…
                        </span>
                      </div>
                    ) : synthesis.status === "error" ? (
                      <div
                        role="alert"
                        className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2.5 text-xs text-rose-800"
                      >
                        <div className="flex items-center gap-2">
                          <AlertCircle
                            className="h-3.5 w-3.5 shrink-0 text-rose-600"
                            aria-hidden="true"
                          />
                          <span>{synthesis.errorMessage}</span>
                        </div>
                        <button
                          type="button"
                          onClick={() => onSynthesizeDimension(dimension.id)}
                          className="inline-flex items-center gap-1 rounded-md border border-rose-300 bg-white px-2.5 py-1 font-medium text-rose-800 hover:bg-rose-100/70"
                        >
                          <RefreshCw className="h-3 w-3" aria-hidden="true" />
                          <span>Retry Synthesis</span>
                        </button>
                      </div>
                    ) : synthesis.status === "cancelled" ? (
                      <div
                        role="status"
                        className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600"
                      >
                        <span>Cross-paper synthesis was cancelled.</span>
                        <button
                          type="button"
                          onClick={() => onSynthesizeDimension(dimension.id)}
                          className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100"
                        >
                          <RefreshCw className="h-3 w-3" aria-hidden="true" />
                          <span>Retry Synthesis</span>
                        </button>
                      </div>
                    ) : (
                      (() => {
                        const citedPapers = getCitedPapersForRun(
                          synthesis.response.citations,
                          run.papers,
                        );
                        return (
                          <div className="space-y-2.5">
                            {synthesis.response.status === "partial" ? (
                              <div className="flex items-start gap-1.5 rounded-md border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                                <AlertTriangle
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600"
                                  aria-hidden="true"
                                />
                                <span>
                                  Partial synthesis: retrieved passages only
                                  partially cover all selected papers for this
                                  dimension.
                                </span>
                              </div>
                            ) : null}

                            {synthesis.response.status ===
                            "insufficient_evidence" ? (
                              <div className="flex items-start gap-1.5 text-xs font-medium text-amber-900">
                                <ShieldAlert
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600"
                                  aria-hidden="true"
                                />
                                <span>
                                  Insufficient verified evidence across the
                                  retrieved passages to synthesize this
                                  dimension.
                                </span>
                              </div>
                            ) : null}

                            <CitationText
                              answer={synthesis.response.answer}
                              citations={synthesis.response.citations}
                              activeCitationLabel={
                                isSynthesisActive ? highlightedLabel : null
                              }
                              onSelectCitation={(label) =>
                                onSelectSynthesisCitation(dimension.id, label)
                              }
                            />

                            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-500">
                              <span>
                                {citedPapers.length > 0
                                  ? `Cited in synthesis (${citedPapers.length} of ${run.papers.length} selected papers): ${citedPapers.map((p) => p.filename).join(", ")}`
                                  : "No verified paper citations returned in this synthesis."}
                              </span>
                              <span>
                                Context:{" "}
                                {formatNumber(
                                  synthesis.response.context_chunk_count,
                                )}{" "}
                                chunks (
                                {formatNumber(
                                  synthesis.response.context_token_count,
                                )}{" "}
                                tokens)
                              </span>
                            </div>
                          </div>
                        );
                      })()
                    )}
                  </article>
                </div>
              ) : null}
            </section>
          );
        })}
      </div>
    </div>
  );
}
