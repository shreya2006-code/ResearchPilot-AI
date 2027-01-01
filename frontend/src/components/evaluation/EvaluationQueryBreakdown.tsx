import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  FileText,
  Loader2,
  UserCheck,
} from "lucide-react";
import type { AnswerStatus, RetrievalHitResponse } from "../../types/api";
import { formatPageSummary, formatScore } from "../../utils/citations";
import {
  computeIrMetricsForGranularity,
  computeJaccardAtK,
  extractHitPageNumbers,
  formatLatencyMs,
  formatMetricValue,
  type ArmQaExecutionState,
  type ArmRetrievalExecutionState,
  type EvaluationQueryCase,
  type EvaluationRunSnapshot,
  type FaithfulnessRating,
  type HumanQaRating,
  type QueryEvaluationResult,
  type RelevanceGranularity,
} from "../../utils/evaluation";
import { formatNumber } from "../../utils/format";
import { CitationText } from "../chat/CitationText";
import { StatusBadge, type StatusTone } from "../common/StatusBadge";

export interface EvaluationQueryBreakdownProps {
  run: EvaluationRunSnapshot;
  results: readonly QueryEvaluationResult[];
  selectedGranularity: RelevanceGranularity;
  onToggleRelevantDocument: (queryId: string, documentId: string) => void;
  onToggleRelevantPages: (
    queryId: string,
    documentId: string,
    pageNumbers: readonly number[],
  ) => void;
  onToggleRelevantChunk: (queryId: string, chunkId: string) => void;
  onUpdateHumanRating: (
    queryId: string,
    arm: "A" | "B",
    patch: Partial<HumanQaRating>,
  ) => void;
  onExportResultsJson: () => void;
  onExportResultsCsv: () => void;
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

function getRankDeltaBadge(
  hit: RetrievalHitResponse,
  otherArmRanksByChunkId: ReadonlyMap<string, number>,
  arm: "A" | "B",
): { label: string; className: string } {
  const otherRank = otherArmRanksByChunkId.get(hit.chunk_id);
  if (otherRank === undefined) {
    return {
      label: arm === "B" ? "New in B" : "Only in A",
      className:
        arm === "B"
          ? "bg-indigo-50 text-indigo-700 ring-1 ring-indigo-200"
          : "bg-slate-100 text-slate-600",
    };
  }
  const diff = otherRank - hit.rank;
  if (diff === 0) {
    return {
      label: "Same rank",
      className: "bg-slate-100 text-slate-600",
    };
  }
  if (diff > 0) {
    return {
      label: `↑ +${diff}`,
      className: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
    };
  }
  return {
    label: `↓ ${diff}`,
    className: "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  };
}

export function EvaluationQueryBreakdown({
  run,
  results,
  selectedGranularity,
  onToggleRelevantDocument,
  onToggleRelevantPages,
  onToggleRelevantChunk,
  onUpdateHumanRating,
  onExportResultsJson,
  onExportResultsCsv,
}: EvaluationQueryBreakdownProps) {
  const [expandedQueryId, setExpandedQueryId] = useState<string | null>(
    results[0]?.queryId ?? null,
  );
  const [selectedCitationNote, setSelectedCitationNote] = useState<
    Record<string, string | null>
  >({});

  const firstQueryIdRef = useRef<string | null>(run.queries[0]?.id ?? null);
  firstQueryIdRef.current = run.queries[0]?.id ?? null;

  useEffect(() => {
    setExpandedQueryId(firstQueryIdRef.current);
    setSelectedCitationNote({});
  }, [run.runId]);

  const queryCaseById = new Map<string, EvaluationQueryCase>(
    run.queries.map((q) => [q.id, q]),
  );

  const renderArmHits = (
    queryCase: EvaluationQueryCase,
    arm: "A" | "B",
    armState: ArmRetrievalExecutionState,
    otherArmState: ArmRetrievalExecutionState,
  ) => {
    const otherRanks = new Map<string, number>();
    if (otherArmState.status === "success") {
      for (const hit of otherArmState.response.results) {
        otherRanks.set(hit.chunk_id, hit.rank);
      }
    }

    const relDocs = new Set(
      queryCase.relevance.documents.map((d) => d.documentId),
    );
    const relPages = new Set(
      queryCase.relevance.pages.map((p) => `${p.documentId}::p${p.pageNumber}`),
    );
    const relChunks = new Set(queryCase.relevance.chunks.map((c) => c.chunkId));

    const armLabel = arm === "A" ? run.armA.name : run.armB.name;

    return (
      <div className="space-y-2.5 rounded-lg border border-slate-200 bg-slate-50/40 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2">
          <span className="text-xs font-semibold text-slate-900">
            Arm {arm}: {armLabel}
          </span>
          {armState.status === "success" ? (
            <span className="font-mono text-[11px] text-slate-600">
              {armState.response.total_results} hits ·{" "}
              {formatLatencyMs(armState.latencyMs)}
              {armState.response.reranked ? " · reranked" : ""}
            </span>
          ) : null}
        </div>

        {armState.status === "idle" ? (
          <p className="py-3 text-xs text-slate-500">Waiting to run…</p>
        ) : armState.status === "loading" ? (
          <div
            role="status"
            className="flex items-center gap-2 py-3 text-xs text-indigo-700"
          >
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            <span>Running retrieval…</span>
          </div>
        ) : armState.status === "cancelled" ? (
          <p className="py-3 text-xs text-slate-500">
            Cancelled before completion.
          </p>
        ) : armState.status === "error" ? (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-md border border-rose-200 bg-rose-50 p-2.5 text-xs text-rose-800"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{armState.errorMessage}</span>
          </div>
        ) : armState.response.results.length === 0 ? (
          <p className="py-3 text-xs text-slate-500">
            No matching passages retrieved.
          </p>
        ) : (
          <div className="space-y-2.5">
            {armState.response.results.map((hit) => {
              const hitPages = extractHitPageNumbers(hit);
              const isDocRel = relDocs.has(hit.document_id);
              const isPageRel =
                hitPages.length > 0 &&
                hitPages.some((p) => relPages.has(`${hit.document_id}::p${p}`));
              const isChunkRel = relChunks.has(hit.chunk_id);
              const delta = getRankDeltaBadge(hit, otherRanks, arm);
              const pageLabel = formatPageSummary(
                hit.page_start,
                hit.page_end,
                hitPages,
              );

              return (
                <article
                  key={`${arm}-${hit.chunk_id}`}
                  className={`rounded-md border bg-white p-2.5 text-xs ${
                    isDocRel || isPageRel || isChunkRel
                      ? "border-emerald-300 ring-1 ring-emerald-200/70"
                      : "border-slate-200"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-2">
                      <span className="inline-flex shrink-0 items-center rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                        #{hit.rank}
                      </span>
                      <div className="min-w-0">
                        <p
                          className="flex items-center gap-1 truncate font-semibold text-slate-900"
                          title={hit.original_filename}
                        >
                          <FileText
                            className="h-3 w-3 shrink-0 text-slate-400"
                            aria-hidden="true"
                          />
                          <span className="truncate">
                            {hit.original_filename}
                          </span>
                        </p>
                        <p className="text-[11px] text-slate-500">
                          {pageLabel} · Chunk #{hit.chunk_index} ·{" "}
                          {formatNumber(hit.token_count)} tok
                        </p>
                      </div>
                    </div>

                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${delta.className}`}
                    >
                      {delta.label}
                    </span>
                  </div>

                  {/* Scores */}
                  <div className="mt-2 flex flex-wrap gap-1 font-mono text-[10px]">
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-700">
                      RRF {formatScore(hit.rrf_score, 4)}
                    </span>
                    {hit.semantic_score !== null ? (
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-600">
                        Sem #{hit.semantic_rank} · {formatScore(hit.semantic_score)}
                      </span>
                    ) : null}
                    {hit.bm25_score !== null ? (
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-slate-600">
                        BM25 #{hit.bm25_rank} · {formatScore(hit.bm25_score)}
                      </span>
                    ) : null}
                    {hit.rerank_score !== null ? (
                      <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-indigo-700">
                        Rerank #{hit.rerank_rank} · {formatScore(hit.rerank_score)}
                      </span>
                    ) : null}
                  </div>

                  {/* Passage Snippet */}
                  <p className="mt-2 line-clamp-3 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-700">
                    {hit.content}
                  </p>

                  {/* 1-Click Relevance Annotation Buttons */}
                  <div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-slate-100 pt-2">
                    <span className="text-[10px] font-medium text-slate-500">
                      Mark Relevant:
                    </span>
                    <button
                      type="button"
                      aria-pressed={isDocRel}
                      onClick={() =>
                        onToggleRelevantDocument(queryCase.id, hit.document_id)
                      }
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-medium transition-colors ${
                        isDocRel
                          ? "bg-emerald-600 text-white"
                          : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      {isDocRel ? (
                        <Check className="h-2.5 w-2.5" aria-hidden="true" />
                      ) : null}
                      <span>Doc</span>
                    </button>

                    <button
                      type="button"
                      aria-pressed={isPageRel}
                      onClick={() =>
                        onToggleRelevantPages(
                          queryCase.id,
                          hit.document_id,
                          hitPages,
                        )
                      }
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-medium transition-colors ${
                        isPageRel
                          ? "bg-emerald-600 text-white"
                          : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      {isPageRel ? (
                        <Check className="h-2.5 w-2.5" aria-hidden="true" />
                      ) : null}
                      <span>Page ({pageLabel})</span>
                    </button>

                    <button
                      type="button"
                      aria-pressed={isChunkRel}
                      onClick={() =>
                        onToggleRelevantChunk(queryCase.id, hit.chunk_id)
                      }
                      className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-medium transition-colors ${
                        isChunkRel
                          ? "bg-emerald-600 text-white"
                          : "border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
                      }`}
                    >
                      {isChunkRel ? (
                        <Check className="h-2.5 w-2.5" aria-hidden="true" />
                      ) : null}
                      <span>Chunk</span>
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  const renderQaCard = (
    queryId: string,
    arm: "A" | "B",
    qaState: ArmQaExecutionState,
    humanRating: HumanQaRating,
  ) => {
    const citKey = `${queryId}-${arm}`;
    const activeCitLabel = selectedCitationNote[citKey] ?? null;

    return (
      <div className="space-y-2.5 rounded-lg border border-indigo-100 bg-indigo-50/25 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-semibold text-indigo-950">
            Arm {arm} Grounded QA
          </span>
          {qaState.status === "success" ? (
            <div className="flex items-center gap-1.5">
              <StatusBadge
                label={getAnswerStatusMeta(qaState.response.status).label}
                tone={getAnswerStatusMeta(qaState.response.status).tone}
              />
              <span className="font-mono text-[11px] text-slate-600">
                {formatLatencyMs(qaState.latencyMs)}
              </span>
            </div>
          ) : null}
        </div>

        {qaState.status === "not_run" ? (
          <p className="text-xs text-slate-500">QA not run.</p>
        ) : qaState.status === "idle" ? (
          <p className="text-xs text-slate-500">Waiting to run QA…</p>
        ) : qaState.status === "loading" ? (
          <div
            role="status"
            className="flex items-center gap-2 py-2 text-xs text-indigo-700"
          >
            <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            <span>Generating grounded answer…</span>
          </div>
        ) : qaState.status === "cancelled" ? (
          <p className="text-xs text-slate-500">QA cancelled.</p>
        ) : qaState.status === "error" ? (
          <div
            role="alert"
            className="rounded border border-rose-200 bg-rose-50 p-2 text-xs text-rose-800"
          >
            {qaState.errorMessage}
          </div>
        ) : (
          <div className="space-y-2.5">
            <div className="rounded-md border border-slate-200 bg-white p-3">
              <CitationText
                answer={qaState.response.answer}
                citations={qaState.response.citations}
                activeCitationLabel={activeCitLabel}
                onSelectCitation={(label) =>
                  setSelectedCitationNote((prev) => ({
                    ...prev,
                    [citKey]: prev[citKey] === label ? null : label,
                  }))
                }
              />

              {activeCitLabel
                ? (() => {
                    const matched = qaState.response.citations.find(
                      (c) =>
                        c.source_label.toUpperCase() ===
                        activeCitLabel.toUpperCase(),
                    );
                    if (!matched) return null;
                    return (
                      <div className="mt-2 rounded border border-indigo-200 bg-indigo-50/50 p-2 text-[11px] text-slate-700">
                        <p className="font-semibold text-indigo-900">
                          {matched.source_label} · {matched.original_filename} (
                          {formatPageSummary(
                            matched.page_start,
                            matched.page_end,
                            matched.page_numbers,
                          )}
                          )
                        </p>
                        {matched.quote ? (
                          <p className="mt-1 italic">&ldquo;{matched.quote}&rdquo;</p>
                        ) : null}
                      </div>
                    );
                  })()
                : null}
            </div>

            <p className="text-[11px] text-slate-600">
              {qaState.response.citations.length} verified citations · Context:{" "}
              {qaState.response.context_chunk_count} chunks (
              {formatNumber(qaState.response.context_token_count)} tokens) · LLM
              tokens:{" "}
              {qaState.response.usage?.total_tokens != null
                ? formatNumber(qaState.response.usage.total_tokens)
                : "N/A"}
            </p>

            {/* Manual Human Review Controls */}
            <div className="space-y-2 rounded-md border border-slate-200 bg-white p-2.5 text-xs">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-indigo-900">
                <UserCheck className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Human-Judged Rating (Manual)</span>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <label className="flex items-center gap-1.5 text-[11px] text-slate-700">
                  <span>Answer Relevance (1–5):</span>
                  <select
                    aria-label={`Arm ${arm} human relevance rating`}
                    value={humanRating.relevanceScore ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      onUpdateHumanRating(queryId, arm, {
                        relevanceScore: raw ? Number.parseInt(raw, 10) : null,
                      });
                    }}
                    className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs"
                  >
                    <option value="">Not rated</option>
                    <option value="1">1 — Irrelevant</option>
                    <option value="2">2 — Weak</option>
                    <option value="3">3 — Partial</option>
                    <option value="4">4 — Good</option>
                    <option value="5">5 — Exact</option>
                  </select>
                </label>

                <label className="flex items-center gap-1.5 text-[11px] text-slate-700">
                  <span>Faithfulness:</span>
                  <select
                    aria-label={`Arm ${arm} human faithfulness rating`}
                    value={humanRating.faithfulness ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value;
                      onUpdateHumanRating(queryId, arm, {
                        faithfulness: raw
                          ? (raw as FaithfulnessRating)
                          : null,
                      });
                    }}
                    className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs"
                  >
                    <option value="">Not rated</option>
                    <option value="supported">Supported</option>
                    <option value="partially_supported">
                      Partially Supported
                    </option>
                    <option value="unsupported">Unsupported</option>
                  </select>
                </label>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <section
      aria-label="Per-query evaluation breakdown"
      className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-slate-50/70 px-5 py-3.5">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Per-Query Retrieval &amp; Grounding Breakdown
          </h2>
          <p className="text-xs text-slate-500">
            Expand any query to inspect ranked hits side by side and mark
            relevant documents, pages, or chunks to recalculate metrics live.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onExportResultsJson}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export Results JSON</span>
          </button>
          <button
            type="button"
            onClick={onExportResultsCsv}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export Results CSV</span>
          </button>
        </div>
      </div>

      <div className="divide-y divide-slate-200">
        {results.map((row, idx) => {
          const queryCase = queryCaseById.get(row.queryId);
          if (!queryCase) return null;

          const isExpanded = expandedQueryId === row.queryId;
          const mA =
            row.armA.status === "success"
              ? computeIrMetricsForGranularity(
                  row.armA.response.results,
                  queryCase.relevance,
                  selectedGranularity,
                  run.topK,
                )
              : null;
          const mB =
            row.armB.status === "success"
              ? computeIrMetricsForGranularity(
                  row.armB.response.results,
                  queryCase.relevance,
                  selectedGranularity,
                  run.topK,
                )
              : null;
          const jaccard =
            row.armA.status === "success" && row.armB.status === "success"
              ? computeJaccardAtK(
                  row.armA.response.results,
                  row.armB.response.results,
                  run.topK,
                )
              : null;

          return (
            <div key={row.queryId} className="bg-white">
              {/* Summary Row Header */}
              <button
                type="button"
                aria-expanded={isExpanded}
                onClick={() =>
                  setExpandedQueryId(isExpanded ? null : row.queryId)
                }
                className="flex w-full flex-col gap-2 px-5 py-3.5 text-left transition-colors hover:bg-slate-50/70 lg:flex-row lg:items-center lg:justify-between"
              >
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-indigo-700">
                      Q{idx + 1}
                    </span>
                    <span className="truncate text-xs font-semibold text-slate-900">
                      {row.query}
                    </span>
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                      {row.executionOrder === "A_THEN_B" ? "A → B" : "B → A"}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-600">
                    <span>
                      Recall@{run.topK}: A{" "}
                      <strong className="font-mono text-slate-900">
                        {formatMetricValue(mA?.recall ?? null)}
                      </strong>{" "}
                      / B{" "}
                      <strong className="font-mono text-indigo-700">
                        {formatMetricValue(mB?.recall ?? null)}
                      </strong>
                    </span>
                    <span>
                      MRR@{run.topK}: A{" "}
                      <strong className="font-mono text-slate-900">
                        {formatMetricValue(mA?.mrr ?? null)}
                      </strong>{" "}
                      / B{" "}
                      <strong className="font-mono text-indigo-700">
                        {formatMetricValue(mB?.mrr ?? null)}
                      </strong>
                    </span>
                    <span>
                      nDCG@{run.topK}: A{" "}
                      <strong className="font-mono text-slate-900">
                        {formatMetricValue(mA?.ndcg ?? null)}
                      </strong>{" "}
                      / B{" "}
                      <strong className="font-mono text-indigo-700">
                        {formatMetricValue(mB?.ndcg ?? null)}
                      </strong>
                    </span>
                    <span>
                      Jaccard:{" "}
                      <strong className="font-mono text-slate-900">
                        {formatMetricValue(jaccard)}
                      </strong>
                    </span>
                    <span>
                      Latency: A{" "}
                      <strong className="font-mono">
                        {row.armA.status === "success"
                          ? formatLatencyMs(row.armA.latencyMs)
                          : row.armA.status}
                      </strong>{" "}
                      / B{" "}
                      <strong className="font-mono">
                        {row.armB.status === "success"
                          ? formatLatencyMs(row.armB.latencyMs)
                          : row.armB.status}
                      </strong>
                    </span>
                  </div>
                </div>

                <span className="inline-flex shrink-0 items-center gap-1 text-xs font-medium text-indigo-700">
                  <span>{isExpanded ? "Hide Details" : "Inspect Hits"}</span>
                  {isExpanded ? (
                    <ChevronUp className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="h-4 w-4" aria-hidden="true" />
                  )}
                </span>
              </button>

              {/* Expanded Side-by-Side Hits + Optional QA */}
              {isExpanded ? (
                <div className="space-y-4 border-t border-slate-100 bg-slate-50/30 px-5 py-4">
                  <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                    {renderArmHits(queryCase, "A", row.armA, row.armB)}
                    {renderArmHits(queryCase, "B", row.armB, row.armA)}
                  </div>

                  {run.includeQa ? (
                    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
                      {renderQaCard(row.queryId, "A", row.qaA, row.humanRatingA)}
                      {renderQaCard(row.queryId, "B", row.qaB, row.humanRatingB)}
                    </div>
                  ) : null}
                </div>
              ) : null}
            </div>
          );
        })}
      </div>
    </section>
  );
}
