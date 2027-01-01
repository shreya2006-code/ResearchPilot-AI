import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { BookOpen, FileText, Quote, Search, ShieldCheck, X } from "lucide-react";
import type {
  QAResponse,
  RetrievalHitResponse,
} from "../../types/api";
import {
  buildCitedLabelMap,
  formatPageSummary,
  formatScore,
  joinCitationsWithChunks,
} from "../../utils/citations";
import { formatNumber } from "../../utils/format";
import { StatusBadge } from "../common/StatusBadge";

export interface InspectableTurn {
  id: string;
  question: string;
  response: QAResponse;
}

export type EvidenceTab = "citations" | "retrieved";

export interface EvidencePanelProps {
  turn: InspectableTurn | null;
  activeTab: EvidenceTab;
  onChangeTab: (tab: EvidenceTab) => void;
  highlightedLabel: string | null;
  navigationNonce: number;
  onSelectCitationLabel: (label: string) => void;
  onCloseMobile?: () => void;
  closeButtonRef?: RefObject<HTMLButtonElement | null>;
}

function ScorePills({ hit }: { hit: RetrievalHitResponse }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
      <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-slate-700">
        Rank #{hit.rank}
      </span>
      <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-slate-700">
        RRF {formatScore(hit.rrf_score, 4)}
      </span>
      {hit.semantic_rank !== null || hit.semantic_score !== null ? (
        <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-slate-600">
          Semantic{" "}
          {hit.semantic_rank !== null ? `#${hit.semantic_rank} · ` : ""}
          {formatScore(hit.semantic_score)}
        </span>
      ) : null}
      {hit.bm25_rank !== null || hit.bm25_score !== null ? (
        <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-slate-600">
          BM25 {hit.bm25_rank !== null ? `#${hit.bm25_rank} · ` : ""}
          {formatScore(hit.bm25_score)}
        </span>
      ) : null}
      {hit.rerank_rank !== null || hit.rerank_score !== null ? (
        <span className="rounded border border-indigo-200 bg-indigo-50 px-1.5 py-0.5 font-mono text-indigo-700">
          Rerank {hit.rerank_rank !== null ? `#${hit.rerank_rank} · ` : ""}
          {formatScore(hit.rerank_score)}
        </span>
      ) : null}
    </div>
  );
}

export function EvidencePanel({
  turn,
  activeTab,
  onChangeTab,
  highlightedLabel,
  navigationNonce,
  onSelectCitationLabel,
  onCloseMobile,
  closeButtonRef,
}: EvidencePanelProps) {
  const cardRefs = useRef<Map<string, HTMLElement>>(new Map());
  const [announcement, setAnnouncement] = useState<string>("");

  const hydratedCitations = useMemo(() => {
    if (!turn) return [];
    return joinCitationsWithChunks(
      turn.response.citations,
      turn.response.retrieved_chunks,
    );
  }, [turn]);

  const citedLabelByChunkId = useMemo(() => {
    if (!turn) return new Map<string, string[]>();
    return buildCitedLabelMap(turn.response.citations);
  }, [turn]);

  useEffect(() => {
    if (
      !turn ||
      !highlightedLabel ||
      navigationNonce === 0 ||
      activeTab !== "citations"
    ) {
      return;
    }

    const normalized = highlightedLabel.trim().toUpperCase();
    const targetCard = cardRefs.current.get(normalized);
    if (targetCard) {
      targetCard.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
      targetCard.focus({ preventScroll: true });
    }

    const matched = hydratedCitations.find(
      (item) => item.citation.source_label.toUpperCase() === normalized,
    );
    if (matched) {
      const pages = formatPageSummary(
        matched.citation.page_start,
        matched.citation.page_end,
        matched.citation.page_numbers,
      );
      setAnnouncement(
        `Inspecting verified citation ${matched.citation.source_label} from ${matched.citation.original_filename}, ${pages}.`,
      );
    }
  }, [turn, highlightedLabel, navigationNonce, activeTab, hydratedCitations]);

  const retrievedChunks = turn?.response.retrieved_chunks ?? null;
  const citationCount = turn?.response.citations.length ?? 0;
  const retrievedCount = retrievedChunks?.length ?? 0;

  return (
    <aside
      aria-label="Source evidence panel"
      className="flex h-full flex-col rounded-xl border border-slate-200 bg-white shadow-2xs"
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-3 border-b border-slate-200 px-4 py-3.5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <ShieldCheck
              className="h-4 w-4 shrink-0 text-indigo-600"
              aria-hidden="true"
            />
            <h2 className="text-sm font-semibold text-slate-900">
              Source Evidence
            </h2>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Extracted passages and verified citations from indexed PDFs (text
            evidence view; original PDF viewer is not embedded)
          </p>
        </div>
        {onCloseMobile ? (
          <button
            ref={closeButtonRef}
            type="button"
            onClick={onCloseMobile}
            aria-label="Close evidence panel"
            className="rounded-md p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900 focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        ) : null}
      </div>

      {/* Screen-reader live announcement for citation jumps */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>

      {!turn ? (
        <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center">
          <div className="flex h-11 w-11 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-slate-400">
            <BookOpen className="h-5 w-5" aria-hidden="true" />
          </div>
          <p className="mt-3 text-sm font-medium text-slate-900">
            No evidence selected yet
          </p>
          <p className="mt-1 max-w-xs text-xs leading-relaxed text-slate-500">
            Ask a question to inspect verified page-level citations, verbatim
            quotes, and ranked retrieval passages from your indexed papers.
          </p>
        </div>
      ) : (
        <>
          {/* Active Turn Summary */}
          <div className="border-b border-slate-100 bg-slate-50/70 px-4 py-2.5">
            <p className="text-[11px] font-medium tracking-wide text-slate-500 uppercase">
              Inspecting Answer For
            </p>
            <p
              className="mt-0.5 line-clamp-2 text-xs font-medium text-slate-800"
              title={turn.question}
            >
              {turn.question}
            </p>
          </div>

          {/* Tabs: Verified Citations vs Retrieved Passages */}
          <div
            role="tablist"
            aria-label="Evidence sections"
            className="grid grid-cols-2 border-b border-slate-200 bg-white px-2 pt-2"
          >
            <button
              type="button"
              role="tab"
              id="evidence-tab-citations"
              aria-selected={activeTab === "citations"}
              aria-controls="evidence-panel-citations"
              onClick={() => onChangeTab("citations")}
              className={`border-b-2 px-3 py-2 text-xs font-medium transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none ${
                activeTab === "citations"
                  ? "border-indigo-600 text-indigo-700"
                  : "border-transparent text-slate-600 hover:text-slate-900"
              }`}
            >
              Verified Citations ({citationCount})
            </button>
            <button
              type="button"
              role="tab"
              id="evidence-tab-retrieved"
              aria-selected={activeTab === "retrieved"}
              aria-controls="evidence-panel-retrieved"
              onClick={() => onChangeTab("retrieved")}
              className={`border-b-2 px-3 py-2 text-xs font-medium transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none ${
                activeTab === "retrieved"
                  ? "border-indigo-600 text-indigo-700"
                  : "border-transparent text-slate-600 hover:text-slate-900"
              }`}
            >
              Retrieved Passages ({retrievedChunks === null ? "—" : retrievedCount})
            </button>
          </div>

          {/* Tab Panel Content */}
          <div className="flex-1 overflow-y-auto p-4">
            {activeTab === "citations" ? (
              <div
                role="tabpanel"
                id="evidence-panel-citations"
                aria-labelledby="evidence-tab-citations"
                className="space-y-3"
              >
                {hydratedCitations.length === 0 ? (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-600">
                    <p className="font-medium text-slate-800">
                      No verified citations for this response
                    </p>
                    <p className="mt-1">
                      {turn.response.status === "insufficient_evidence"
                        ? "The retrieved passages did not contain sufficient verified evidence to cite for this question."
                        : "No verified source citations were returned."}
                    </p>
                    {retrievedCount > 0 ? (
                      <button
                        type="button"
                        onClick={() => onChangeTab("retrieved")}
                        className="mt-2 font-medium text-indigo-600 hover:text-indigo-700"
                      >
                        Inspect {retrievedCount} retrieved{" "}
                        {retrievedCount === 1 ? "passage" : "passages"} →
                      </button>
                    ) : null}
                  </div>
                ) : (
                  hydratedCitations.map(({ citation, matchedChunk }) => {
                    const normalizedLabel = citation.source_label
                      .trim()
                      .toUpperCase();
                    const isHighlighted =
                      highlightedLabel?.trim().toUpperCase() ===
                      normalizedLabel;
                    const pageSummary = formatPageSummary(
                      citation.page_start,
                      citation.page_end,
                      citation.page_numbers,
                    );

                    return (
                      <article
                        key={`${turn.id}-${citation.source_label}-${citation.chunk_id}`}
                        ref={(el) => {
                          if (el) {
                            cardRefs.current.set(normalizedLabel, el);
                          } else {
                            cardRefs.current.delete(normalizedLabel);
                          }
                        }}
                        tabIndex={-1}
                        onClick={() =>
                          onSelectCitationLabel(citation.source_label)
                        }
                        aria-label={`Verified source ${citation.source_label}: ${citation.original_filename}, ${pageSummary}`}
                        className={`rounded-lg border p-3.5 transition-colors focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:outline-none ${
                          isHighlighted
                            ? "border-indigo-400 bg-indigo-50/40 ring-2 ring-indigo-500/40"
                            : "border-slate-200 bg-white hover:border-slate-300"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex min-w-0 items-start gap-2">
                            <span className="inline-flex shrink-0 items-center rounded bg-indigo-600 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-white">
                              {citation.source_label}
                            </span>
                            <div className="min-w-0">
                              <p
                                className="truncate text-xs font-semibold text-slate-900"
                                title={citation.original_filename}
                              >
                                {citation.original_filename}
                              </p>
                              <p className="mt-0.5 text-[11px] text-slate-600">
                                {pageSummary} · Chunk #{citation.chunk_index}
                              </p>
                            </div>
                          </div>
                          <StatusBadge label="Verified Source" tone="success" />
                        </div>

                        {/* Exact page spans */}
                        {citation.page_spans.length > 0 ? (
                          <div className="mt-2.5 flex flex-wrap gap-1.5">
                            {citation.page_spans.map((span) => (
                              <span
                                key={`${span.document_page_id}-${span.char_start}-${span.char_end}`}
                                className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                              >
                                p. {span.page_number} · chars {span.char_start}–
                                {span.char_end}
                              </span>
                            ))}
                          </div>
                        ) : null}

                        {/* Verbatim Quote */}
                        {citation.quote ? (
                          <blockquote className="mt-3 rounded-md border-l-2 border-indigo-400 bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-800">
                            <div className="mb-1 flex items-center gap-1 text-[10px] font-semibold tracking-wide text-indigo-700 uppercase">
                              <Quote className="h-3 w-3" aria-hidden="true" />
                              <span>Verified Verbatim Quote</span>
                            </div>
                            <p className="italic">&ldquo;{citation.quote}&rdquo;</p>
                          </blockquote>
                        ) : null}

                        {/* Matching Retrieved Chunk Text & Scores */}
                        {matchedChunk ? (
                          <div className="mt-3 space-y-2 border-t border-slate-100 pt-2.5">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-[10px] font-semibold tracking-wide text-slate-500 uppercase">
                                Source Passage Text
                              </span>
                              <span className="text-[10px] text-slate-500">
                                {formatNumber(matchedChunk.token_count)} tokens
                              </span>
                            </div>
                            <p className="max-h-44 overflow-y-auto whitespace-pre-wrap rounded-md border border-slate-100 bg-slate-50/70 p-2.5 text-xs leading-relaxed text-slate-700">
                              {matchedChunk.content}
                            </p>
                            <ScorePills hit={matchedChunk} />
                          </div>
                        ) : null}
                      </article>
                    );
                  })
                )}
              </div>
            ) : (
              <div
                role="tabpanel"
                id="evidence-panel-retrieved"
                aria-labelledby="evidence-tab-retrieved"
                className="space-y-3"
              >
                {retrievedChunks === null ? (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
                    Retrieved passage payloads were not included in this API
                    response.
                  </div>
                ) : retrievedChunks.length === 0 ? (
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
                    <div className="flex items-center gap-2 font-medium text-slate-800">
                      <Search className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                      <span>No matching passages retrieved</span>
                    </div>
                    <p className="mt-1">
                      Try broadening your document scope, switching retrieval
                      mode, or ensuring relevant papers are indexed.
                    </p>
                  </div>
                ) : (
                  retrievedChunks.map((hit) => {
                    const citedLabels = citedLabelByChunkId.get(hit.chunk_id);
                    const pageSummary = formatPageSummary(
                      hit.page_start,
                      hit.page_end,
                      hit.page_spans.map((s) => s.page_number),
                    );
                    return (
                      <article
                        key={`${turn.id}-hit-${hit.chunk_id}`}
                        className="rounded-lg border border-slate-200 bg-white p-3.5"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex min-w-0 items-start gap-2">
                            <FileText
                              className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400"
                              aria-hidden="true"
                            />
                            <div className="min-w-0">
                              <p
                                className="truncate text-xs font-semibold text-slate-900"
                                title={hit.original_filename}
                              >
                                {hit.original_filename}
                              </p>
                              <p className="mt-0.5 text-[11px] text-slate-600">
                                {pageSummary} · Chunk #{hit.chunk_index} ·{" "}
                                {formatNumber(hit.token_count)} tokens
                              </p>
                            </div>
                          </div>
                          {citedLabels && citedLabels.length > 0 ? (
                            <StatusBadge
                              label={`Cited ${citedLabels.join(", ")}`}
                              tone="accent"
                            />
                          ) : (
                            <StatusBadge label="Uncited" tone="neutral" />
                          )}
                        </div>

                        {hit.page_spans.length > 0 ? (
                          <div className="mt-2 flex flex-wrap gap-1.5">
                            {hit.page_spans.map((span) => (
                              <span
                                key={`${span.document_page_id}-${span.char_start}-${span.char_end}`}
                                className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                              >
                                p. {span.page_number} · chars {span.char_start}–
                                {span.char_end}
                              </span>
                            ))}
                          </div>
                        ) : null}

                        <p className="mt-2.5 max-h-44 overflow-y-auto whitespace-pre-wrap rounded-md border border-slate-100 bg-slate-50/70 p-2.5 text-xs leading-relaxed text-slate-700">
                          {hit.content}
                        </p>

                        <div className="mt-2.5">
                          <ScorePills hit={hit} />
                        </div>
                      </article>
                    );
                  })
                )}
              </div>
            )}
          </div>
        </>
      )}
    </aside>
  );
}
