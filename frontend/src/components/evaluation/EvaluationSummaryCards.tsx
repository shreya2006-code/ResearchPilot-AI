import {
  Activity,
  Clock,
  Info,
  Layers,
  Sparkles,
  UserCheck,
} from "lucide-react";
import {
  formatLatencyMs,
  formatMetricDelta,
  formatMetricValue,
  type EvaluationAggregateSummary,
  type EvaluationRunSnapshot,
  type RelevanceGranularity,
} from "../../utils/evaluation";
import { StatusBadge, type StatusTone } from "../common/StatusBadge";

export interface EvaluationSummaryCardsProps {
  run: EvaluationRunSnapshot;
  summary: EvaluationAggregateSummary;
  selectedGranularity: RelevanceGranularity;
  onChangeGranularity: (granularity: RelevanceGranularity) => void;
  isRunning: boolean;
  progressLabel: string;
}

const GRANULARITY_TABS: ReadonlyArray<{
  id: RelevanceGranularity;
  label: string;
  hint: string;
}> = [
  { id: "document", label: "Document (Recommended)", hint: "Unique document IDs" },
  { id: "page", label: "Page", hint: "Unique (document, page) pairs" },
  { id: "chunk", label: "Chunk", hint: "Exact chunk UUIDs" },
];

function DeltaBadge({
  delta,
  lowerIsBetter = false,
}: {
  delta: string | null;
  lowerIsBetter?: boolean;
}) {
  if (delta === null) {
    return (
      <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-500">
        Δ N/A
      </span>
    );
  }
  const numeric = Number.parseFloat(delta);
  const isNeutral = !Number.isFinite(numeric) || numeric === 0;
  const isPositiveOutcome = lowerIsBetter ? numeric < 0 : numeric > 0;
  const colorClass = isNeutral
    ? "bg-slate-100 text-slate-600"
    : isPositiveOutcome
      ? "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200/70"
      : "bg-rose-50 text-rose-700 ring-1 ring-rose-200/70";

  return (
    <span className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-medium ${colorClass}`}>
      Δ {delta}
    </span>
  );
}

export function EvaluationSummaryCards({
  run,
  summary,
  selectedGranularity,
  onChangeGranularity,
  isRunning,
  progressLabel,
}: EvaluationSummaryCardsProps) {
  const granA = summary.armA.byGranularity[selectedGranularity];
  const granB = summary.armB.byGranularity[selectedGranularity];
  const hasAnyLabelled = granA.labelledCount > 0 || granB.labelledCount > 0;

  const irCards: ReadonlyArray<{
    title: string;
    aVal: number | null;
    bVal: number | null;
  }> = [
    {
      title: `Recall@${run.topK}`,
      aVal: granA.meanRecall,
      bVal: granB.meanRecall,
    },
    {
      title: `Hit Rate@${run.topK}`,
      aVal: granA.meanHitRate,
      bVal: granB.meanHitRate,
    },
    {
      title: `MRR@${run.topK}`,
      aVal: granA.meanMrr,
      bVal: granB.meanMrr,
    },
    {
      title: `nDCG@${run.topK}`,
      aVal: granA.meanNdcg,
      bVal: granB.meanNdcg,
    },
  ];

  const medianLatencyDelta =
    summary.armA.latency && summary.armB.latency
      ? `${summary.armB.latency.medianMs - summary.armA.latency.medianMs >= 0 ? "+" : ""}${Math.round(summary.armB.latency.medianMs - summary.armA.latency.medianMs)} ms`
      : null;

  const totalCancelled =
    summary.armA.cancelledCount +
    summary.armB.cancelledCount +
    summary.armA.qa.cancelledCount +
    summary.armB.qa.cancelledCount;
  const totalFailed =
    summary.armA.failedCount +
    summary.armB.failedCount +
    summary.armA.qa.failedCount +
    summary.armB.qa.failedCount;

  let runStatusLabel = "Run Complete";
  let runStatusTone: StatusTone = "success";
  if (isRunning) {
    runStatusLabel = progressLabel || "Running…";
    runStatusTone = "accent";
  } else if (totalCancelled > 0 || progressLabel === "Cancelled") {
    runStatusLabel = "Cancelled";
    runStatusTone = "neutral";
  } else if (totalFailed > 0) {
    runStatusLabel = "Completed with Errors";
    runStatusTone = "warning";
  }

  const qaLoading = summary.armA.qa.loadingCount + summary.armB.qa.loadingCount;
  const qaIdle = summary.armA.qa.idleCount + summary.armB.qa.idleCount;
  const qaSucceeded =
    summary.armA.qa.succeededCount + summary.armB.qa.succeededCount;
  const qaFailed = summary.armA.qa.failedCount + summary.armB.qa.failedCount;
  const qaCancelled =
    summary.armA.qa.cancelledCount + summary.armB.qa.cancelledCount;
  const qaExecuted = qaSucceeded + qaFailed;

  let qaSectionLabel = "Not Run";
  let qaSectionTone: StatusTone = "neutral";
  if (run.includeQa) {
    if (qaLoading > 0 || (isRunning && qaExecuted > 0 && qaIdle > 0)) {
      qaSectionLabel = "QA Running…";
      qaSectionTone = "accent";
    } else if (isRunning && qaIdle > 0) {
      qaSectionLabel = "QA Pending";
      qaSectionTone = "neutral";
    } else if (qaCancelled > 0 || progressLabel === "Cancelled") {
      qaSectionLabel = "QA Cancelled";
      qaSectionTone = "neutral";
    } else if (qaFailed > 0) {
      qaSectionLabel = "QA Completed with Errors";
      qaSectionTone = "warning";
    } else if (qaSucceeded > 0) {
      qaSectionLabel = "QA Complete";
      qaSectionTone = "success";
    } else {
      qaSectionLabel = "QA Pending";
      qaSectionTone = "neutral";
    }
  }

  return (
    <section
      aria-label="Evaluation summary metrics"
      className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-2xs"
    >
      {/* Header & Granularity Switcher */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Activity className="h-4 w-4 text-indigo-600" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-900">
              Evaluation Summary ({run.armA.name} vs. {run.armB.name})
            </h2>
            <StatusBadge
              label={runStatusLabel}
              tone={runStatusTone}
            />
            {!run.includeQa ? (
              <StatusBadge label="LLM-Free Retrieval" tone="neutral" />
            ) : null}
          </div>
          <p className="text-xs text-slate-500">
            Top-K = {run.topK} · {run.queries.length}{" "}
            {run.queries.length === 1 ? "query" : "queries"} ·{" "}
            {run.documentIds.length === 0
              ? "Corpus-wide"
              : `${run.documentIds.length} scoped papers`}{" "}
            ·{" "}
            {run.warmupEnabled
              ? "Warm-up enabled (1 unmeasured call/arm)"
              : "Warm-up off (may include cold-start overhead)"}
          </p>
        </div>

        {/* Strict Separate Granularity Selector */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[11px] font-medium text-slate-500">
            Metric Granularity:
          </span>
          <div
            role="tablist"
            aria-label="Relevance metric granularity"
            className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5"
          >
            {GRANULARITY_TABS.map((tab) => {
              const count = summary.labelledQueryCounts[tab.id];
              const selected = selectedGranularity === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  title={tab.hint}
                  onClick={() => onChangeGranularity(tab.id)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                    selected
                      ? "bg-white text-indigo-700 shadow-2xs ring-1 ring-slate-200"
                      : "text-slate-600 hover:text-slate-900"
                  }`}
                >
                  {tab.label} ({count})
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {run.warmupWarning ? (
        <div
          role="status"
          className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
        >
          <Info className="h-3.5 w-3.5 shrink-0 text-amber-600" aria-hidden="true" />
          <span>{run.warmupWarning}</span>
        </div>
      ) : null}

      {/* Unlabelled Notice */}
      {!hasAnyLabelled ? (
        <div
          role="status"
          className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-xs text-slate-700"
        >
          <Info className="h-4 w-4 shrink-0 text-indigo-600" aria-hidden="true" />
          <span>
            <strong>N/A — add relevance labels</strong> for{" "}
            <span className="font-medium">{selectedGranularity}</span>{" "}
            granularity in the setup editor or click &ldquo;Mark Relevant&rdquo;
            on retrieved results below to compute Recall@{run.topK}, Hit Rate@
            {run.topK}, MRR@{run.topK}, and nDCG@{run.topK}.
          </span>
        </div>
      ) : null}

      {/* IR Quality Metrics Grid */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {irCards.map((card) => (
          <div
            key={card.title}
            className="rounded-lg border border-slate-200 bg-slate-50/50 p-3.5"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-800">
                {card.title}
              </span>
              <DeltaBadge delta={formatMetricDelta(card.aVal, card.bVal)} />
            </div>

            {hasAnyLabelled ? (
              <div className="mt-2.5 grid grid-cols-2 gap-2">
                <div>
                  <p className="text-[10px] font-medium tracking-wide text-slate-500 uppercase">
                    Arm A
                  </p>
                  <p className="font-mono text-base font-semibold text-slate-900">
                    {formatMetricValue(card.aVal)}
                  </p>
                </div>
                <div>
                  <p className="text-[10px] font-medium tracking-wide text-indigo-600 uppercase">
                    Arm B
                  </p>
                  <p className="font-mono text-base font-semibold text-indigo-700">
                    {formatMetricValue(card.bVal)}
                  </p>
                </div>
              </div>
            ) : (
              <p className="mt-2.5 text-xs font-medium text-slate-500">
                N/A — add relevance labels
              </p>
            )}

            <p className="mt-2 text-[11px] text-slate-500">
              Labelled ({selectedGranularity}): Arm A {granA.labelledCount}/
              {run.queries.length} · Arm B {granB.labelledCount}/
              {run.queries.length}
            </p>
          </div>
        ))}
      </div>

      {/* Latency & Overlap Diagnostics */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        {/* Client Round-Trip Retrieval Latency */}
        <div className="rounded-lg border border-slate-200 bg-white p-4 lg:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <Clock className="h-4 w-4 text-slate-500" aria-hidden="true" />
              <h3 className="text-xs font-semibold text-slate-900">
                Retrieval Client Round-Trip Latency
              </h3>
            </div>
            <DeltaBadge delta={medianLatencyDelta} lowerIsBetter />
          </div>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Measured via browser performance.now() (includes local HTTP &amp;
            JSON overhead; failed/cancelled excluded).
          </p>

          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="rounded-md border border-slate-100 bg-slate-50/70 p-2.5 text-xs">
              <p className="font-semibold text-slate-800">
                Arm A ({summary.armA.succeededCount} ok
                {summary.armA.failedCount > 0
                  ? `, ${summary.armA.failedCount} failed`
                  : ""}
                {summary.armA.cancelledCount > 0
                  ? `, ${summary.armA.cancelledCount} cancelled`
                  : ""}
                )
              </p>
              <dl className="mt-1.5 grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div>
                  <dt className="text-slate-500">Mean</dt>
                  <dd className="font-semibold text-slate-900">
                    {formatLatencyMs(summary.armA.latency?.meanMs ?? null)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Median</dt>
                  <dd className="font-semibold text-slate-900">
                    {formatLatencyMs(summary.armA.latency?.medianMs ?? null)}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">p95</dt>
                  <dd className="font-semibold text-slate-900">
                    {formatLatencyMs(summary.armA.latency?.p95Ms ?? null)}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="rounded-md border border-indigo-100 bg-indigo-50/40 p-2.5 text-xs">
              <p className="font-semibold text-indigo-950">
                Arm B ({summary.armB.succeededCount} ok
                {summary.armB.failedCount > 0
                  ? `, ${summary.armB.failedCount} failed`
                  : ""}
                {summary.armB.cancelledCount > 0
                  ? `, ${summary.armB.cancelledCount} cancelled`
                  : ""}
                )
              </p>
              <dl className="mt-1.5 grid grid-cols-3 gap-2 font-mono text-[11px]">
                <div>
                  <dt className="text-indigo-700/80">Mean</dt>
                  <dd className="font-semibold text-indigo-950">
                    {formatLatencyMs(summary.armB.latency?.meanMs ?? null)}
                  </dd>
                </div>
                <div>
                  <dt className="text-indigo-700/80">Median</dt>
                  <dd className="font-semibold text-indigo-950">
                    {formatLatencyMs(summary.armB.latency?.medianMs ?? null)}
                  </dd>
                </div>
                <div>
                  <dt className="text-indigo-700/80">p95</dt>
                  <dd className="font-semibold text-indigo-950">
                    {formatLatencyMs(summary.armB.latency?.p95Ms ?? null)}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </div>

        {/* Chunk Overlap (Jaccard@K) */}
        <div className="rounded-lg border border-slate-200 bg-white p-4 lg:col-span-5">
          <div className="flex items-center gap-1.5">
            <Layers className="h-4 w-4 text-slate-500" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-slate-900">
              Top-{run.topK} Chunk Overlap (Jaccard@{run.topK})
            </h3>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Reference-free overlap between Arm A and Arm B retrieved chunk IDs.
          </p>
          <p className="mt-3 font-mono text-2xl font-semibold text-slate-900">
            {formatMetricValue(summary.meanJaccardAtK)}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Computed across {summary.overlapCount} paired{" "}
            {summary.overlapCount === 1 ? "query" : "queries"}.
          </p>
          {summary.armB.rerankModels.length > 0 ||
          summary.armA.rerankModels.length > 0 ? (
            <p className="mt-2 truncate font-mono text-[10px] text-indigo-700">
              Reranker:{" "}
              {[
                ...new Set([
                  ...summary.armA.rerankModels,
                  ...summary.armB.rerankModels,
                ]),
              ].join(", ")}
            </p>
          ) : null}
        </div>
      </div>

      {/* Optional End-to-End QA Telemetry & Human-Judged Ratings */}
      <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Sparkles className="h-4 w-4 text-indigo-600" aria-hidden="true" />
            <h3 className="text-xs font-semibold text-slate-900">
              End-to-End Grounded QA Telemetry &amp; Human Review
            </h3>
          </div>
          <StatusBadge label={qaSectionLabel} tone={qaSectionTone} />
        </div>

        {!run.includeQa ? (
          <p className="mt-2 text-xs text-slate-600">
            <strong>Not Run</strong> — End-to-end QA comparison was disabled
            (LLM-free retrieval evaluation). Answer latency, citation telemetry,
            and manual human relevance/faithfulness ratings are unavailable
            unless QA comparison is explicitly enabled.
          </p>
        ) : (
          <div className="mt-3 grid grid-cols-1 gap-3 lg:grid-cols-2">
            {(
              [
                { label: "Arm A QA", stats: summary.armA.qa },
                { label: "Arm B QA", stats: summary.armB.qa },
              ] as const
            ).map(({ label, stats }) => (
              <div
                key={label}
                className="space-y-2 rounded-md border border-slate-200 bg-white p-3 text-xs"
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-900">{label}</span>
                  <span className="text-[11px] text-slate-500">
                    {stats.succeededCount} ok
                    {stats.failedCount > 0 ? `, ${stats.failedCount} failed` : ""}
                    {stats.cancelledCount > 0
                      ? `, ${stats.cancelledCount} cancelled`
                      : ""}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4">
                  <div>
                    <span className="block text-slate-500">Answer Latency (Med)</span>
                    <span className="font-mono font-semibold text-slate-900">
                      {formatLatencyMs(stats.latency?.medianMs ?? null)}
                    </span>
                  </div>
                  <div>
                    <span className="block text-slate-500">Avg Citations</span>
                    <span className="font-mono font-semibold text-slate-900">
                      {formatMetricValue(stats.meanVerifiedCitations, 2)}
                    </span>
                  </div>
                  <div>
                    <span className="block text-slate-500">Avg Context</span>
                    <span className="font-mono font-semibold text-slate-900">
                      {stats.meanContextChunks !== null
                        ? `${stats.meanContextChunks.toFixed(1)} ch`
                        : "N/A"}
                    </span>
                  </div>
                  <div>
                    <span className="block text-slate-500">Avg LLM Tokens</span>
                    <span className="font-mono font-semibold text-slate-900">
                      {stats.meanTotalTokens !== null
                        ? Math.round(stats.meanTotalTokens)
                        : "N/A"}
                    </span>
                  </div>
                </div>

                <p className="text-[11px] text-slate-600">
                  Statuses: {stats.statusCounts.answered} answered ·{" "}
                  {stats.statusCounts.partial} partial ·{" "}
                  {stats.statusCounts.insufficient_evidence} insufficient
                </p>

                <div className="border-t border-slate-100 pt-2">
                  <div className="flex items-center gap-1 text-[11px] font-medium text-indigo-800">
                    <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Human-Judged Ratings (Manual — Not Automated)</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600">
                    Relevance (1–5):{" "}
                    <span className="font-mono font-semibold text-slate-900">
                      {stats.meanHumanRelevance !== null
                        ? `${stats.meanHumanRelevance.toFixed(2)} (${stats.humanRelevanceCount} rated)`
                        : "Not rated"}
                    </span>{" "}
                    · Faithfulness:{" "}
                    <span className="font-mono font-semibold text-slate-900">
                      {stats.humanFaithfulnessCount > 0
                        ? `${stats.faithfulnessCounts.supported} supported / ${stats.faithfulnessCounts.partially_supported} partial / ${stats.faithfulnessCounts.unsupported} unsupported`
                        : "Not rated"}
                    </span>
                  </p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
