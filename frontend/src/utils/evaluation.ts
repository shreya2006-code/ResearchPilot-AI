import { ApiError } from "../api/client";
import {
  API_LIMITS,
  type AnswerStatus,
  type QAResponse,
  type RetrievalHitResponse,
  type RetrievalMode,
  type RetrievalSearchResponse,
} from "../types/api";

export const MAX_EVALUATION_QUERIES = 50;
export const DEFAULT_EVALUATION_TOP_K = 10;
export const EVALUATION_SUITE_SCHEMA_VERSION = 1 as const;
export const MAX_IMPORT_SUITE_BYTES = 512 * 1024;
export const MAX_RELEVANCE_GRADE = 3;

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

export function isValidUuid(value: string): boolean {
  return UUID_RE.test(value.trim());
}

/**
 * Parses a positive 1-indexed page number from text input without silent
 * rounding or truncation. Rejects non-digits, leading zeros, <= 0, decimals,
 * and integers exceeding Number.MAX_SAFE_INTEGER.
 */
export function parseSafePageNumberInput(raw: string): number | null {
  const trimmed = raw.trim();
  if (!/^[1-9]\d*$/.test(trimmed)) {
    return null;
  }
  const parsed = Number(trimmed);
  if (!Number.isSafeInteger(parsed) || String(parsed) !== trimmed) {
    return null;
  }
  return parsed;
}

export type RelevanceGranularity = "document" | "page" | "chunk";

export type FaithfulnessRating =
  | "supported"
  | "partially_supported"
  | "unsupported";

export interface EvaluationArmConfig {
  id: "A" | "B";
  name: string;
  mode: RetrievalMode;
  rerank: boolean;
}

export const DEFAULT_ARM_A: EvaluationArmConfig = {
  id: "A",
  name: "Baseline (Semantic)",
  mode: "semantic",
  rerank: false,
};

export const DEFAULT_ARM_B: EvaluationArmConfig = {
  id: "B",
  name: "Improved (Hybrid + Rerank)",
  mode: "hybrid",
  rerank: true,
};

export interface EvaluationArmPreset {
  id: string;
  label: string;
  description: string;
  armA: EvaluationArmConfig;
  armB: EvaluationArmConfig;
}

export const EVALUATION_ARM_PRESETS: readonly EvaluationArmPreset[] = [
  {
    id: "baseline-vs-improved",
    label: "Baseline vs. Hybrid + Rerank",
    description: "Semantic (no rerank) vs. Hybrid + Cross-Encoder Rerank",
    armA: { ...DEFAULT_ARM_A },
    armB: { ...DEFAULT_ARM_B },
  },
  {
    id: "semantic-vs-hybrid",
    label: "Semantic vs. Hybrid",
    description: "Vector-only vs. Hybrid RRF (reranking off for both)",
    armA: {
      id: "A",
      name: "Semantic (No Rerank)",
      mode: "semantic",
      rerank: false,
    },
    armB: {
      id: "B",
      name: "Hybrid RRF (No Rerank)",
      mode: "hybrid",
      rerank: false,
    },
  },
  {
    id: "hybrid-vs-rerank",
    label: "Hybrid vs. Hybrid + Rerank",
    description: "Isolate the impact of cross-encoder reranking over Hybrid RRF",
    armA: {
      id: "A",
      name: "Hybrid RRF (No Rerank)",
      mode: "hybrid",
      rerank: false,
    },
    armB: {
      id: "B",
      name: "Hybrid + Rerank",
      mode: "hybrid",
      rerank: true,
    },
  },
];

export interface DocumentRelevanceLabel {
  documentId: string;
  grade: number;
}

export interface PageRelevanceLabel {
  documentId: string;
  pageNumber: number;
  grade: number;
}

export interface ChunkRelevanceLabel {
  chunkId: string;
  grade: number;
}

export interface QueryRelevanceLabels {
  documents: DocumentRelevanceLabel[];
  pages: PageRelevanceLabel[];
  chunks: ChunkRelevanceLabel[];
}

export interface EvaluationQueryCase {
  id: string;
  query: string;
  relevance: QueryRelevanceLabels;
}

export interface HumanQaRating {
  relevanceScore: number | null; // 1..5
  faithfulness: FaithfulnessRating | null;
}

export type ArmRetrievalExecutionState =
  | { status: "idle" }
  | { status: "loading" }
  | {
      status: "success";
      response: RetrievalSearchResponse;
      latencyMs: number;
    }
  | {
      status: "error";
      errorMessage: string;
      errorCode: string;
      httpStatus: number;
    }
  | { status: "cancelled" };

export type ArmQaExecutionState =
  | { status: "not_run" }
  | { status: "idle" }
  | { status: "loading" }
  | {
      status: "success";
      response: QAResponse;
      latencyMs: number;
    }
  | {
      status: "error";
      errorMessage: string;
      errorCode: string;
      httpStatus: number;
    }
  | { status: "cancelled" };

export interface QueryEvaluationResult {
  queryId: string;
  query: string;
  executionOrder: "A_THEN_B" | "B_THEN_A";
  armA: ArmRetrievalExecutionState;
  armB: ArmRetrievalExecutionState;
  qaA: ArmQaExecutionState;
  qaB: ArmQaExecutionState;
  humanRatingA: HumanQaRating;
  humanRatingB: HumanQaRating;
}

export interface EvaluationRunSnapshot {
  runId: number;
  armA: EvaluationArmConfig;
  armB: EvaluationArmConfig;
  topK: number;
  documentIds: string[];
  warmupEnabled: boolean;
  warmupWarning: string | null;
  includeQa: boolean;
  queries: EvaluationQueryCase[];
  startedAt: string;
}

export interface IrMetrics {
  recall: number;
  hitRate: number;
  mrr: number;
  ndcg: number;
  relevantCount: number;
  retrievedRelevantCount: number;
}

export interface QueryGranularityMetrics {
  document: IrMetrics | null;
  page: IrMetrics | null;
  chunk: IrMetrics | null;
}

export interface LatencySummary {
  count: number;
  meanMs: number;
  medianMs: number;
  p95Ms: number;
  minMs: number;
  maxMs: number;
}

export interface GranularityAggregateMetrics {
  labelledCount: number;
  totalSucceededCount: number;
  meanRecall: number | null;
  meanHitRate: number | null;
  meanMrr: number | null;
  meanNdcg: number | null;
}

export interface QaArmAggregateTelemetry {
  idleCount: number;
  loadingCount: number;
  succeededCount: number;
  failedCount: number;
  cancelledCount: number;
  statusCounts: Record<AnswerStatus, number>;
  meanVerifiedCitations: number | null;
  meanContextChunks: number | null;
  meanContextTokens: number | null;
  meanTotalTokens: number | null;
  latency: LatencySummary | null;
  humanRelevanceCount: number;
  meanHumanRelevance: number | null;
  humanFaithfulnessCount: number;
  faithfulnessCounts: Record<FaithfulnessRating, number>;
}

export interface ArmAggregateMetrics {
  succeededCount: number;
  failedCount: number;
  cancelledCount: number;
  rerankedCount: number;
  rerankModels: string[];
  latency: LatencySummary | null;
  byGranularity: Record<RelevanceGranularity, GranularityAggregateMetrics>;
  qa: QaArmAggregateTelemetry;
}

export interface EvaluationAggregateSummary {
  totalQueries: number;
  armA: ArmAggregateMetrics;
  armB: ArmAggregateMetrics;
  labelledQueryCounts: Record<RelevanceGranularity, number>;
  overlapCount: number;
  meanJaccardAtK: number | null;
}

export function createEmptyRelevanceLabels(): QueryRelevanceLabels {
  return {
    documents: [],
    pages: [],
    chunks: [],
  };
}

export function createEmptyHumanRating(): HumanQaRating {
  return {
    relevanceScore: null,
    faithfulness: null,
  };
}

export function cloneRelevanceLabels(
  labels: QueryRelevanceLabels,
): QueryRelevanceLabels {
  return {
    documents: labels.documents.map((item) => ({ ...item })),
    pages: labels.pages.map((item) => ({ ...item })),
    chunks: labels.chunks.map((item) => ({ ...item })),
  };
}

export function getEffectiveMaxTopK(
  armA: Pick<EvaluationArmConfig, "rerank">,
  armB: Pick<EvaluationArmConfig, "rerank">,
): number {
  return armA.rerank || armB.rerank
    ? API_LIMITS.rerankerCandidateLimit
    : API_LIMITS.maxRetrievalTopK;
}

export function makePageKey(documentId: string, pageNumber: number): string {
  return `${documentId}::p${pageNumber}`;
}

/**
 * Extracts exact page numbers for a retrieval hit.
 * Uses `page_spans` when non-empty; falls back to `page_start..page_end`
 * only when `page_spans` is absent/empty.
 */
export function extractHitPageNumbers(
  hit: Pick<RetrievalHitResponse, "page_spans" | "page_start" | "page_end">,
): number[] {
  if (hit.page_spans.length > 0) {
    const unique = new Set<number>();
    for (const span of hit.page_spans) {
      if (Number.isInteger(span.page_number) && span.page_number >= 1) {
        unique.add(span.page_number);
      }
    }
    return Array.from(unique).sort((a, b) => a - b);
  }

  const start = Math.max(1, Math.trunc(hit.page_start));
  const end = Math.max(start, Math.trunc(hit.page_end));
  const pages: number[] = [];
  for (let p = start; p <= end; p += 1) {
    pages.push(p);
  }
  return pages;
}

/**
 * Returns deduplicated retrieved keys in first-seen rank order for a single granularity,
 * strictly bounded to at most `topK` unique items.
 */
export function extractDeduplicatedKeysAtK(
  hits: readonly RetrievalHitResponse[],
  granularity: RelevanceGranularity,
  topK: number,
): string[] {
  const k = Math.max(1, Math.trunc(topK));
  const boundedHits = hits.slice(0, k);
  const seen = new Set<string>();
  const ordered: string[] = [];

  for (const hit of boundedHits) {
    if (granularity === "document") {
      if (!seen.has(hit.document_id)) {
        seen.add(hit.document_id);
        ordered.push(hit.document_id);
      }
    } else if (granularity === "chunk") {
      if (!seen.has(hit.chunk_id)) {
        seen.add(hit.chunk_id);
        ordered.push(hit.chunk_id);
      }
    } else {
      const pages = extractHitPageNumbers(hit);
      for (const pageNum of pages) {
        const key = makePageKey(hit.document_id, pageNum);
        if (!seen.has(key)) {
          seen.add(key);
          ordered.push(key);
          if (ordered.length >= k) {
            return ordered;
          }
        }
      }
    }

    if (ordered.length >= k) {
      return ordered;
    }
  }

  return ordered;
}

function buildRelevanceGradeMap(
  labels: QueryRelevanceLabels,
  granularity: RelevanceGranularity,
): Map<string, number> {
  const map = new Map<string, number>();
  if (granularity === "document") {
    for (const item of labels.documents) {
      if (item.grade > 0) {
        const existing = map.get(item.documentId) ?? 0;
        map.set(item.documentId, Math.max(existing, item.grade));
      }
    }
  } else if (granularity === "page") {
    for (const item of labels.pages) {
      if (item.grade > 0) {
        const key = makePageKey(item.documentId, item.pageNumber);
        const existing = map.get(key) ?? 0;
        map.set(key, Math.max(existing, item.grade));
      }
    }
  } else {
    for (const item of labels.chunks) {
      if (item.grade > 0) {
        const existing = map.get(item.chunkId) ?? 0;
        map.set(item.chunkId, Math.max(existing, item.grade));
      }
    }
  }
  return map;
}

export function computeRecallAtK(
  deduplicatedKeys: readonly string[],
  relevanceGrades: ReadonlyMap<string, number>,
): number | null {
  if (relevanceGrades.size === 0) {
    return null;
  }
  let matched = 0;
  for (const key of deduplicatedKeys) {
    if ((relevanceGrades.get(key) ?? 0) > 0) {
      matched += 1;
    }
  }
  return matched / relevanceGrades.size;
}

export function computeHitRateAtK(
  deduplicatedKeys: readonly string[],
  relevanceGrades: ReadonlyMap<string, number>,
): number | null {
  if (relevanceGrades.size === 0) {
    return null;
  }
  for (const key of deduplicatedKeys) {
    if ((relevanceGrades.get(key) ?? 0) > 0) {
      return 1;
    }
  }
  return 0;
}

export function computeMrrAtK(
  deduplicatedKeys: readonly string[],
  relevanceGrades: ReadonlyMap<string, number>,
): number | null {
  if (relevanceGrades.size === 0) {
    return null;
  }
  for (let i = 0; i < deduplicatedKeys.length; i += 1) {
    const key = deduplicatedKeys[i];
    if (key !== undefined && (relevanceGrades.get(key) ?? 0) > 0) {
      return 1 / (i + 1);
    }
  }
  return 0;
}

export function computeNdcgAtK(
  deduplicatedKeys: readonly string[],
  relevanceGrades: ReadonlyMap<string, number>,
  topK: number,
): number | null {
  if (relevanceGrades.size === 0) {
    return null;
  }
  const k = Math.max(1, Math.trunc(topK));
  const bounded = deduplicatedKeys.slice(0, k);

  let dcg = 0;
  for (let i = 0; i < bounded.length; i += 1) {
    const key = bounded[i];
    const rel = key !== undefined ? (relevanceGrades.get(key) ?? 0) : 0;
    if (rel > 0) {
      dcg += (Math.pow(2, rel) - 1) / Math.log2(i + 2);
    }
  }

  const idealGrades = Array.from(relevanceGrades.values())
    .filter((grade) => grade > 0)
    .sort((a, b) => b - a)
    .slice(0, k);

  let idcg = 0;
  for (let i = 0; i < idealGrades.length; i += 1) {
    const rel = idealGrades[i] ?? 0;
    if (rel > 0) {
      idcg += (Math.pow(2, rel) - 1) / Math.log2(i + 2);
    }
  }

  if (idcg <= 0) {
    return 0;
  }
  return dcg / idcg;
}

export function computeIrMetricsForGranularity(
  hits: readonly RetrievalHitResponse[],
  labels: QueryRelevanceLabels,
  granularity: RelevanceGranularity,
  topK: number,
): IrMetrics | null {
  const gradeMap = buildRelevanceGradeMap(labels, granularity);
  if (gradeMap.size === 0) {
    return null;
  }

  const deduplicated = extractDeduplicatedKeysAtK(hits, granularity, topK);
  let retrievedRelevantCount = 0;
  for (const key of deduplicated) {
    if ((gradeMap.get(key) ?? 0) > 0) {
      retrievedRelevantCount += 1;
    }
  }

  return {
    recall: computeRecallAtK(deduplicated, gradeMap) ?? 0,
    hitRate: computeHitRateAtK(deduplicated, gradeMap) ?? 0,
    mrr: computeMrrAtK(deduplicated, gradeMap) ?? 0,
    ndcg: computeNdcgAtK(deduplicated, gradeMap, topK) ?? 0,
    relevantCount: gradeMap.size,
    retrievedRelevantCount,
  };
}

export function evaluateHitsAllGranularities(
  hits: readonly RetrievalHitResponse[],
  labels: QueryRelevanceLabels,
  topK: number,
): QueryGranularityMetrics {
  return {
    document: computeIrMetricsForGranularity(hits, labels, "document", topK),
    page: computeIrMetricsForGranularity(hits, labels, "page", topK),
    chunk: computeIrMetricsForGranularity(hits, labels, "chunk", topK),
  };
}

/**
 * Computes chunk-ID Jaccard@K overlap between Arm A and Arm B results.
 */
export function computeJaccardAtK(
  hitsA: readonly RetrievalHitResponse[],
  hitsB: readonly RetrievalHitResponse[],
  topK: number,
): number {
  const k = Math.max(1, Math.trunc(topK));
  const setA = new Set(hitsA.slice(0, k).map((h) => h.chunk_id));
  const setB = new Set(hitsB.slice(0, k).map((h) => h.chunk_id));

  if (setA.size === 0 && setB.size === 0) {
    return 1;
  }

  let intersection = 0;
  for (const id of setA) {
    if (setB.has(id)) {
      intersection += 1;
    }
  }
  const union = setA.size + setB.size - intersection;
  return union === 0 ? 1 : intersection / union;
}

/**
 * Nearest-rank percentile on a non-empty ascending sorted numeric array.
 */
export function nearestRankPercentile(
  sortedValues: readonly number[],
  percentile: number,
): number {
  if (sortedValues.length === 0) {
    throw new Error("Cannot compute percentile of an empty array.");
  }
  const clamped = Math.min(1, Math.max(0, percentile));
  const index = Math.max(
    0,
    Math.min(sortedValues.length - 1, Math.ceil(clamped * sortedValues.length) - 1),
  );
  return sortedValues[index]!;
}

export function computeLatencySummary(
  latenciesMs: readonly number[],
): LatencySummary | null {
  const valid = latenciesMs
    .filter((v) => typeof v === "number" && Number.isFinite(v) && v >= 0)
    .sort((a, b) => a - b);

  if (valid.length === 0) {
    return null;
  }

  let sum = 0;
  for (const val of valid) {
    sum += val;
  }

  return {
    count: valid.length,
    meanMs: sum / valid.length,
    medianMs: nearestRankPercentile(valid, 0.5),
    p95Ms: nearestRankPercentile(valid, 0.95),
    minMs: valid[0]!,
    maxMs: valid[valid.length - 1]!,
  };
}

function aggregateSingleArm(
  results: readonly QueryEvaluationResult[],
  queriesById: ReadonlyMap<string, EvaluationQueryCase>,
  arm: "A" | "B",
  topK: number,
): ArmAggregateMetrics {
  let succeededCount = 0;
  let failedCount = 0;
  let cancelledCount = 0;
  let rerankedCount = 0;
  const rerankModelsSet = new Set<string>();
  const retrievalLatencies: number[] = [];

  const granSums: Record<
    RelevanceGranularity,
    { count: number; recall: number; hitRate: number; mrr: number; ndcg: number }
  > = {
    document: { count: 0, recall: 0, hitRate: 0, mrr: 0, ndcg: 0 },
    page: { count: 0, recall: 0, hitRate: 0, mrr: 0, ndcg: 0 },
    chunk: { count: 0, recall: 0, hitRate: 0, mrr: 0, ndcg: 0 },
  };

  let qaIdle = 0;
  let qaLoading = 0;
  let qaSucceeded = 0;
  let qaFailed = 0;
  let qaCancelled = 0;
  const statusCounts: Record<AnswerStatus, number> = {
    answered: 0,
    partial: 0,
    insufficient_evidence: 0,
  };
  let citationSum = 0;
  let contextChunksSum = 0;
  let contextTokensSum = 0;
  let totalTokensSum = 0;
  let totalTokensCount = 0;
  const qaLatencies: number[] = [];

  let humanRelSum = 0;
  let humanRelCount = 0;
  let humanFaithCount = 0;
  const faithfulnessCounts: Record<FaithfulnessRating, number> = {
    supported: 0,
    partially_supported: 0,
    unsupported: 0,
  };

  for (const row of results) {
    const armState = arm === "A" ? row.armA : row.armB;
    const qaState = arm === "A" ? row.qaA : row.qaB;
    const humanRating = arm === "A" ? row.humanRatingA : row.humanRatingB;

    if (armState.status === "success") {
      succeededCount += 1;
      retrievalLatencies.push(armState.latencyMs);
      if (armState.response.reranked) {
        rerankedCount += 1;
        if (armState.response.rerank_model) {
          rerankModelsSet.add(armState.response.rerank_model);
        }
      }

      const queryCase = queriesById.get(row.queryId);
      if (queryCase) {
        const evaluated = evaluateHitsAllGranularities(
          armState.response.results,
          queryCase.relevance,
          topK,
        );
        for (const gran of ["document", "page", "chunk"] as const) {
          const m = evaluated[gran];
          if (m !== null) {
            granSums[gran].count += 1;
            granSums[gran].recall += m.recall;
            granSums[gran].hitRate += m.hitRate;
            granSums[gran].mrr += m.mrr;
            granSums[gran].ndcg += m.ndcg;
          }
        }
      }
    } else if (armState.status === "error") {
      failedCount += 1;
    } else if (armState.status === "cancelled") {
      cancelledCount += 1;
    }

    if (qaState.status === "success") {
      qaSucceeded += 1;
      qaLatencies.push(qaState.latencyMs);
      statusCounts[qaState.response.status] += 1;
      citationSum += qaState.response.citations.length;
      contextChunksSum += qaState.response.context_chunk_count;
      contextTokensSum += qaState.response.context_token_count;
      if (qaState.response.usage?.total_tokens != null) {
        totalTokensSum += qaState.response.usage.total_tokens;
        totalTokensCount += 1;
      }

      if (
        humanRating.relevanceScore !== null &&
        humanRating.relevanceScore >= 1 &&
        humanRating.relevanceScore <= 5
      ) {
        humanRelSum += humanRating.relevanceScore;
        humanRelCount += 1;
      }
      if (humanRating.faithfulness !== null) {
        humanFaithCount += 1;
        faithfulnessCounts[humanRating.faithfulness] += 1;
      }
    } else if (qaState.status === "error") {
      qaFailed += 1;
    } else if (qaState.status === "cancelled") {
      qaCancelled += 1;
    } else if (qaState.status === "idle") {
      qaIdle += 1;
    } else if (qaState.status === "loading") {
      qaLoading += 1;
    }
  }

  const buildGranAggregate = (
    gran: RelevanceGranularity,
  ): GranularityAggregateMetrics => {
    const bucket = granSums[gran];
    return {
      labelledCount: bucket.count,
      totalSucceededCount: succeededCount,
      meanRecall: bucket.count > 0 ? bucket.recall / bucket.count : null,
      meanHitRate: bucket.count > 0 ? bucket.hitRate / bucket.count : null,
      meanMrr: bucket.count > 0 ? bucket.mrr / bucket.count : null,
      meanNdcg: bucket.count > 0 ? bucket.ndcg / bucket.count : null,
    };
  };

  return {
    succeededCount,
    failedCount,
    cancelledCount,
    rerankedCount,
    rerankModels: Array.from(rerankModelsSet),
    latency: computeLatencySummary(retrievalLatencies),
    byGranularity: {
      document: buildGranAggregate("document"),
      page: buildGranAggregate("page"),
      chunk: buildGranAggregate("chunk"),
    },
    qa: {
      idleCount: qaIdle,
      loadingCount: qaLoading,
      succeededCount: qaSucceeded,
      failedCount: qaFailed,
      cancelledCount: qaCancelled,
      statusCounts,
      meanVerifiedCitations:
        qaSucceeded > 0 ? citationSum / qaSucceeded : null,
      meanContextChunks:
        qaSucceeded > 0 ? contextChunksSum / qaSucceeded : null,
      meanContextTokens:
        qaSucceeded > 0 ? contextTokensSum / qaSucceeded : null,
      meanTotalTokens:
        totalTokensCount > 0 ? totalTokensSum / totalTokensCount : null,
      latency: computeLatencySummary(qaLatencies),
      humanRelevanceCount: humanRelCount,
      meanHumanRelevance:
        humanRelCount > 0 ? humanRelSum / humanRelCount : null,
      humanFaithfulnessCount: humanFaithCount,
      faithfulnessCounts,
    },
  };
}

export function aggregateEvaluationRun(
  run: EvaluationRunSnapshot,
  results: readonly QueryEvaluationResult[],
): EvaluationAggregateSummary {
  const queriesById = new Map(run.queries.map((q) => [q.id, q]));
  const armA = aggregateSingleArm(results, queriesById, "A", run.topK);
  const armB = aggregateSingleArm(results, queriesById, "B", run.topK);

  const labelledQueryCounts: Record<RelevanceGranularity, number> = {
    document: 0,
    page: 0,
    chunk: 0,
  };

  let overlapCount = 0;
  let jaccardSum = 0;
  for (const row of results) {
    const anyArmSucceeded =
      row.armA.status === "success" || row.armB.status === "success";
    if (anyArmSucceeded) {
      const queryCase = queriesById.get(row.queryId);
      if (queryCase) {
        if (queryCase.relevance.documents.some((d) => d.grade > 0)) {
          labelledQueryCounts.document += 1;
        }
        if (queryCase.relevance.pages.some((p) => p.grade > 0)) {
          labelledQueryCounts.page += 1;
        }
        if (queryCase.relevance.chunks.some((c) => c.grade > 0)) {
          labelledQueryCounts.chunk += 1;
        }
      }
    }

    if (row.armA.status === "success" && row.armB.status === "success") {
      overlapCount += 1;
      jaccardSum += computeJaccardAtK(
        row.armA.response.results,
        row.armB.response.results,
        run.topK,
      );
    }
  }

  return {
    totalQueries: run.queries.length,
    armA,
    armB,
    labelledQueryCounts,
    overlapCount,
    meanJaccardAtK: overlapCount > 0 ? jaccardSum / overlapCount : null,
  };
}

export function areRelevanceLabelsEqual(
  a: QueryRelevanceLabels,
  b: QueryRelevanceLabels,
): boolean {
  const mapsEqual = (
    mapA: ReadonlyMap<string, number>,
    mapB: ReadonlyMap<string, number>,
  ): boolean => {
    if (mapA.size !== mapB.size) {
      return false;
    }
    for (const [key, grade] of mapA) {
      if (mapB.get(key) !== grade) {
        return false;
      }
    }
    return true;
  };

  return (
    mapsEqual(
      buildRelevanceGradeMap(a, "document"),
      buildRelevanceGradeMap(b, "document"),
    ) &&
    mapsEqual(
      buildRelevanceGradeMap(a, "page"),
      buildRelevanceGradeMap(b, "page"),
    ) &&
    mapsEqual(
      buildRelevanceGradeMap(a, "chunk"),
      buildRelevanceGradeMap(b, "chunk"),
    )
  );
}

export function hasEvaluationSetupChanged(
  run: EvaluationRunSnapshot | null,
  current: {
    armA: EvaluationArmConfig;
    armB: EvaluationArmConfig;
    topK: number;
    documentIds: readonly string[];
    warmupEnabled: boolean;
    includeQa: boolean;
    queries: readonly EvaluationQueryCase[];
  },
): boolean {
  if (!run) {
    return false;
  }

  if (
    run.armA.mode !== current.armA.mode ||
    run.armA.rerank !== current.armA.rerank ||
    run.armB.mode !== current.armB.mode ||
    run.armB.rerank !== current.armB.rerank ||
    run.topK !== current.topK ||
    run.warmupEnabled !== current.warmupEnabled ||
    run.includeQa !== current.includeQa
  ) {
    return true;
  }

  if (run.documentIds.length !== current.documentIds.length) {
    return true;
  }
  for (let i = 0; i < run.documentIds.length; i += 1) {
    if (run.documentIds[i] !== current.documentIds[i]) {
      return true;
    }
  }

  if (run.queries.length !== current.queries.length) {
    return true;
  }
  for (let i = 0; i < run.queries.length; i += 1) {
    const rq = run.queries[i];
    const cq = current.queries[i];
    if (
      !rq ||
      !cq ||
      rq.id !== cq.id ||
      rq.query.trim() !== cq.query.trim() ||
      !areRelevanceLabelsEqual(rq.relevance, cq.relevance)
    ) {
      return true;
    }
  }

  return false;
}

export function formatEvaluationApiError(error: unknown): {
  message: string;
  errorCode: string;
  httpStatus: number;
} {
  if (error instanceof ApiError) {
    if (error.status === 429) {
      return {
        message: error.detail
          ? `${error.detail} Wait briefly before re-running.`
          : "Rate limit reached. Wait briefly before re-running.",
        errorCode: error.errorCode,
        httpStatus: error.status,
      };
    }
    if (error.status === 503) {
      return {
        message: error.detail || "Service is temporarily unavailable.",
        errorCode: error.errorCode,
        httpStatus: error.status,
      };
    }
    if (error.status === 504) {
      return {
        message: error.detail || "Request timed out.",
        errorCode: error.errorCode,
        httpStatus: error.status,
      };
    }
    return {
      message: error.detail || "Unable to complete evaluation request.",
      errorCode: error.errorCode,
      httpStatus: error.status,
    };
  }

  return {
    message: "An unexpected error occurred during evaluation.",
    errorCode: "request_failed",
    httpStatus: 0,
  };
}

// ---------------------------------------------------------------------------
// Versioned JSON Suite Serialization & Strict Runtime Validation
// ---------------------------------------------------------------------------

export interface SerializedEvaluationSuite {
  version: typeof EVALUATION_SUITE_SCHEMA_VERSION;
  exported_at: string;
  queries: Array<{
    id: string;
    query: string;
    relevant_documents: Array<{ document_id: string; grade: number }>;
    relevant_pages: Array<{
      document_id: string;
      page_number: number;
      grade: number;
    }>;
    relevant_chunks: Array<{ chunk_id: string; grade: number }>;
  }>;
}

export function serializeEvaluationSuite(
  queries: readonly EvaluationQueryCase[],
): SerializedEvaluationSuite {
  return {
    version: EVALUATION_SUITE_SCHEMA_VERSION,
    exported_at: new Date().toISOString(),
    queries: queries.map((item) => ({
      id: item.id,
      query: item.query.trim(),
      relevant_documents: item.relevance.documents.map((d) => ({
        document_id: d.documentId,
        grade: d.grade,
      })),
      relevant_pages: item.relevance.pages.map((p) => ({
        document_id: p.documentId,
        page_number: p.pageNumber,
        grade: p.grade,
      })),
      relevant_chunks: item.relevance.chunks.map((c) => ({
        chunk_id: c.chunkId,
        grade: c.grade,
      })),
    })),
  };
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parsePositiveGrade(raw: unknown, fieldPath: string): number {
  if (raw === undefined) {
    return 1;
  }
  if (
    typeof raw !== "number" ||
    !Number.isInteger(raw) ||
    raw < 1 ||
    raw > MAX_RELEVANCE_GRADE
  ) {
    throw new Error(
      `${fieldPath} must be an integer between 1 and ${MAX_RELEVANCE_GRADE}.`,
    );
  }
  return raw;
}

function parseUuidId(raw: unknown, fieldPath: string): string {
  if (typeof raw !== "string" || !isValidUuid(raw)) {
    throw new Error(`${fieldPath} must be a valid UUID string.`);
  }
  return raw.trim().toLowerCase();
}

export function parseEvaluationSuiteJson(rawJson: string): EvaluationQueryCase[] {
  if (rawJson.length > MAX_IMPORT_SUITE_BYTES) {
    throw new Error(
      `Evaluation suite JSON exceeds the maximum size of ${Math.round(MAX_IMPORT_SUITE_BYTES / 1024)} KB.`,
    );
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    throw new Error("Invalid JSON syntax in evaluation suite file.");
  }

  if (!isPlainRecord(parsed)) {
    throw new Error("Evaluation suite root must be a JSON object.");
  }

  if (parsed.version !== EVALUATION_SUITE_SCHEMA_VERSION) {
    throw new Error(
      `Unsupported suite schema version. Expected version ${EVALUATION_SUITE_SCHEMA_VERSION}.`,
    );
  }

  if (!Array.isArray(parsed.queries)) {
    throw new Error("Evaluation suite must include a 'queries' array.");
  }
  if (parsed.queries.length === 0) {
    throw new Error("Evaluation suite must contain at least 1 query.");
  }
  if (parsed.queries.length > MAX_EVALUATION_QUERIES) {
    throw new Error(
      `Evaluation suite must not exceed ${MAX_EVALUATION_QUERIES} queries.`,
    );
  }

  const seenIds = new Set<string>();
  const result: EvaluationQueryCase[] = [];

  for (let i = 0; i < parsed.queries.length; i += 1) {
    const entry = parsed.queries[i];
    const prefix = `queries[${i}]`;
    if (!isPlainRecord(entry)) {
      throw new Error(`${prefix} must be an object.`);
    }

    if (typeof entry.query !== "string" || !entry.query.trim()) {
      throw new Error(`${prefix}.query must be a non-empty string.`);
    }
    const cleanedQuery = entry.query.trim();
    if (cleanedQuery.length > API_LIMITS.maxQueryLength) {
      throw new Error(
        `${prefix}.query exceeds maximum length of ${API_LIMITS.maxQueryLength} characters.`,
      );
    }

    let id =
      typeof entry.id === "string" && entry.id.trim()
        ? entry.id.trim()
        : `imported-q-${i + 1}`;
    while (seenIds.has(id)) {
      id = `${id}-${i + 1}`;
    }
    seenIds.add(id);

    const relevance = createEmptyRelevanceLabels();

    // Document labels: support `relevant_documents` (objects) or `relevant_document_ids` (strings)
    const rawDocs = entry.relevant_documents ?? entry.relevant_document_ids;
    if (rawDocs !== undefined) {
      if (!Array.isArray(rawDocs)) {
        throw new Error(`${prefix}.relevant_documents must be an array.`);
      }
      const seenDocIds = new Set<string>();
      for (let j = 0; j < rawDocs.length; j += 1) {
        const item = rawDocs[j];
        let docId: string;
        let grade = 1;
        if (typeof item === "string") {
          docId = parseUuidId(item, `${prefix}.relevant_documents[${j}]`);
        } else if (isPlainRecord(item)) {
          docId = parseUuidId(
            item.document_id,
            `${prefix}.relevant_documents[${j}].document_id`,
          );
          grade = parsePositiveGrade(
            item.grade,
            `${prefix}.relevant_documents[${j}].grade`,
          );
        } else {
          throw new Error(
            `${prefix}.relevant_documents[${j}] must be a UUID string or { document_id, grade } object.`,
          );
        }
        if (!seenDocIds.has(docId)) {
          seenDocIds.add(docId);
          relevance.documents.push({ documentId: docId, grade });
        }
      }
    }

    // Page labels: `relevant_pages`
    if (entry.relevant_pages !== undefined) {
      if (!Array.isArray(entry.relevant_pages)) {
        throw new Error(`${prefix}.relevant_pages must be an array.`);
      }
      const seenPages = new Set<string>();
      for (let j = 0; j < entry.relevant_pages.length; j += 1) {
        const item = entry.relevant_pages[j];
        if (!isPlainRecord(item)) {
          throw new Error(`${prefix}.relevant_pages[${j}] must be an object.`);
        }
        const docId = parseUuidId(
          item.document_id,
          `${prefix}.relevant_pages[${j}].document_id`,
        );
        const pageNum = item.page_number;
        if (
          typeof pageNum !== "number" ||
          !Number.isSafeInteger(pageNum) ||
          pageNum < 1
        ) {
          throw new Error(
            `${prefix}.relevant_pages[${j}].page_number must be a safe positive integer (>= 1).`,
          );
        }
        const grade = parsePositiveGrade(
          item.grade,
          `${prefix}.relevant_pages[${j}].grade`,
        );
        const key = makePageKey(docId, pageNum);
        if (!seenPages.has(key)) {
          seenPages.add(key);
          relevance.pages.push({
            documentId: docId,
            pageNumber: pageNum,
            grade,
          });
        }
      }
    }

    // Chunk labels: support `relevant_chunks` (objects) or `relevant_chunk_ids` (strings)
    const rawChunks = entry.relevant_chunks ?? entry.relevant_chunk_ids;
    if (rawChunks !== undefined) {
      if (!Array.isArray(rawChunks)) {
        throw new Error(`${prefix}.relevant_chunks must be an array.`);
      }
      const seenChunkIds = new Set<string>();
      for (let j = 0; j < rawChunks.length; j += 1) {
        const item = rawChunks[j];
        let chunkId: string;
        let grade = 1;
        if (typeof item === "string") {
          chunkId = parseUuidId(item, `${prefix}.relevant_chunks[${j}]`);
        } else if (isPlainRecord(item)) {
          chunkId = parseUuidId(
            item.chunk_id,
            `${prefix}.relevant_chunks[${j}].chunk_id`,
          );
          grade = parsePositiveGrade(
            item.grade,
            `${prefix}.relevant_chunks[${j}].grade`,
          );
        } else {
          throw new Error(
            `${prefix}.relevant_chunks[${j}] must be a UUID string or { chunk_id, grade } object.`,
          );
        }
        if (!seenChunkIds.has(chunkId)) {
          seenChunkIds.add(chunkId);
          relevance.chunks.push({ chunkId, grade });
        }
      }
    }

    result.push({
      id,
      query: cleanedQuery,
      relevance,
    });
  }

  return result;
}

// ---------------------------------------------------------------------------
// Result Exports (JSON & Formula-Safe CSV)
// ---------------------------------------------------------------------------

const FORMULA_INJECTION_RE = /^[\s]*[=+\-@\t\r]/;

/**
 * Escapes a single CSV field according to RFC 4180 while neutralizing
 * spreadsheet formula injection (`=`, `+`, `-`, `@`, tab, CR prefixes).
 */
export function escapeCsvCell(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) {
    return "";
  }
  const raw = String(value);
  const safe =
    typeof value === "string" && FORMULA_INJECTION_RE.test(raw)
      ? `'${raw}`
      : raw;
  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function exportEvaluationResultsToCsv(
  run: EvaluationRunSnapshot,
  results: readonly QueryEvaluationResult[],
  granularity: RelevanceGranularity,
): string {
  const queriesById = new Map(run.queries.map((q) => [q.id, q]));
  const headers = [
    "query_id",
    "query",
    "granularity",
    "execution_order",
    "arm_a_mode",
    "arm_a_rerank",
    "arm_a_status",
    "arm_a_latency_ms",
    "arm_a_recall",
    "arm_a_hit_rate",
    "arm_a_mrr",
    "arm_a_ndcg",
    "arm_b_mode",
    "arm_b_rerank",
    "arm_b_status",
    "arm_b_latency_ms",
    "arm_b_recall",
    "arm_b_hit_rate",
    "arm_b_mrr",
    "arm_b_ndcg",
    "jaccard_at_k",
    "qa_a_status",
    "qa_a_answer_status",
    "qa_a_latency_ms",
    "qa_a_citations",
    "qa_a_human_relevance",
    "qa_a_human_faithfulness",
    "qa_b_status",
    "qa_b_answer_status",
    "qa_b_latency_ms",
    "qa_b_citations",
    "qa_b_human_relevance",
    "qa_b_human_faithfulness",
  ];

  const lines: string[] = [headers.join(",")];

  for (const row of results) {
    const queryCase = queriesById.get(row.queryId);
    const labels = queryCase?.relevance ?? createEmptyRelevanceLabels();

    const mA =
      row.armA.status === "success"
        ? computeIrMetricsForGranularity(
            row.armA.response.results,
            labels,
            granularity,
            run.topK,
          )
        : null;
    const mB =
      row.armB.status === "success"
        ? computeIrMetricsForGranularity(
            row.armB.response.results,
            labels,
            granularity,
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

    const cells: Array<string | number | boolean | null> = [
      row.queryId,
      row.query,
      granularity,
      row.executionOrder,
      run.armA.mode,
      run.armA.rerank,
      row.armA.status,
      row.armA.status === "success" ? Number(row.armA.latencyMs.toFixed(2)) : null,
      mA !== null ? Number(mA.recall.toFixed(4)) : null,
      mA !== null ? Number(mA.hitRate.toFixed(4)) : null,
      mA !== null ? Number(mA.mrr.toFixed(4)) : null,
      mA !== null ? Number(mA.ndcg.toFixed(4)) : null,
      run.armB.mode,
      run.armB.rerank,
      row.armB.status,
      row.armB.status === "success" ? Number(row.armB.latencyMs.toFixed(2)) : null,
      mB !== null ? Number(mB.recall.toFixed(4)) : null,
      mB !== null ? Number(mB.hitRate.toFixed(4)) : null,
      mB !== null ? Number(mB.mrr.toFixed(4)) : null,
      mB !== null ? Number(mB.ndcg.toFixed(4)) : null,
      jaccard !== null ? Number(jaccard.toFixed(4)) : null,
      row.qaA.status,
      row.qaA.status === "success" ? row.qaA.response.status : null,
      row.qaA.status === "success" ? Number(row.qaA.latencyMs.toFixed(2)) : null,
      row.qaA.status === "success" ? row.qaA.response.citations.length : null,
      row.humanRatingA.relevanceScore,
      row.humanRatingA.faithfulness,
      row.qaB.status,
      row.qaB.status === "success" ? row.qaB.response.status : null,
      row.qaB.status === "success" ? Number(row.qaB.latencyMs.toFixed(2)) : null,
      row.qaB.status === "success" ? row.qaB.response.citations.length : null,
      row.humanRatingB.relevanceScore,
      row.humanRatingB.faithfulness,
    ];

    lines.push(cells.map((cell) => escapeCsvCell(cell)).join(","));
  }

  return lines.join("\n");
}

export function exportEvaluationResultsToJson(
  run: EvaluationRunSnapshot,
  results: readonly QueryEvaluationResult[],
  summary: EvaluationAggregateSummary,
): string {
  return JSON.stringify(
    {
      schema_version: EVALUATION_SUITE_SCHEMA_VERSION,
      exported_at: new Date().toISOString(),
      latency_note:
        "All latency measurements are client round-trip timings measured via performance.now() and include local HTTP and serialization overhead.",
      config: {
        arm_a: run.armA,
        arm_b: run.armB,
        top_k: run.topK,
        document_ids: run.documentIds.length > 0 ? run.documentIds : null,
        warmup_enabled: run.warmupEnabled,
        include_qa: run.includeQa,
        started_at: run.startedAt,
      },
      summary,
      results,
    },
    null,
    2,
  );
}

export function formatMetricValue(value: number | null, decimals = 3): string {
  if (value === null || !Number.isFinite(value)) {
    return "N/A";
  }
  return value.toFixed(decimals);
}

export function formatLatencyMs(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "N/A";
  }
  return `${Math.round(value)} ms`;
}

export function formatMetricDelta(
  armAValue: number | null,
  armBValue: number | null,
  decimals = 3,
): string | null {
  if (
    armAValue === null ||
    armBValue === null ||
    !Number.isFinite(armAValue) ||
    !Number.isFinite(armBValue)
  ) {
    return null;
  }
  const delta = armBValue - armAValue;
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(decimals)}`;
}
