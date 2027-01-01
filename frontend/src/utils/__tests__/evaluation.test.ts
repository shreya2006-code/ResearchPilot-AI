import { describe, expect, it } from "vitest";
import type { RetrievalHitResponse } from "../../types/api";
import {
  aggregateEvaluationRun,
  areRelevanceLabelsEqual,
  computeIrMetricsForGranularity,
  computeJaccardAtK,
  computeLatencySummary,
  computeNdcgAtK,
  createEmptyHumanRating,
  createEmptyRelevanceLabels,
  DEFAULT_ARM_A,
  DEFAULT_ARM_B,
  escapeCsvCell,
  evaluateHitsAllGranularities,
  exportEvaluationResultsToCsv,
  extractDeduplicatedKeysAtK,
  extractHitPageNumbers,
  hasEvaluationSetupChanged,
  MAX_EVALUATION_QUERIES,
  nearestRankPercentile,
  parseEvaluationSuiteJson,
  parseSafePageNumberInput,
  serializeEvaluationSuite,
  type EvaluationRunSnapshot,
  type QueryEvaluationResult,
} from "../evaluation";

function makeHit(
  overrides: Partial<RetrievalHitResponse> = {},
): RetrievalHitResponse {
  return {
    rank: 1,
    chunk_id: "chunk-1",
    document_id: "doc-1",
    original_filename: "paper_one.pdf",
    chunk_index: 0,
    content: "Sample passage text.",
    token_count: 100,
    page_start: 1,
    page_end: 1,
    page_spans: [
      {
        document_page_id: "pg-1",
        page_number: 1,
        char_start: 0,
        char_end: 50,
      },
    ],
    rrf_score: 0.032,
    semantic_rank: 1,
    semantic_score: 0.9,
    bm25_rank: 1,
    bm25_score: 8.5,
    rerank_rank: null,
    rerank_score: null,
    ...overrides,
  };
}

describe("evaluation metrics and utilities", () => {
  it("computes exact Recall@K, Hit Rate@K, MRR@K, and nDCG@K for perfect, partial, zero, and rank-2/rank-3 hits", () => {
    const hits = [
      makeHit({ rank: 1, chunk_id: "c1", document_id: "d1" }),
      makeHit({ rank: 2, chunk_id: "c2", document_id: "d2" }),
      makeHit({ rank: 3, chunk_id: "c3", document_id: "d3" }),
    ];

    // Perfect ranking (relevant at rank 1 and 2)
    const perfect = computeIrMetricsForGranularity(
      hits,
      {
        documents: [
          { documentId: "d1", grade: 1 },
          { documentId: "d2", grade: 1 },
        ],
        pages: [],
        chunks: [],
      },
      "document",
      3,
    );
    expect(perfect).not.toBeNull();
    expect(perfect!.recall).toBeCloseTo(1.0, 6);
    expect(perfect!.hitRate).toBe(1);
    expect(perfect!.mrr).toBeCloseTo(1.0, 6);
    expect(perfect!.ndcg).toBeCloseTo(1.0, 6);

    // Zero relevance match
    const zero = computeIrMetricsForGranularity(
      hits,
      {
        documents: [{ documentId: "d99", grade: 1 }],
        pages: [],
        chunks: [],
      },
      "document",
      3,
    );
    expect(zero).not.toBeNull();
    expect(zero!.recall).toBe(0);
    expect(zero!.hitRate).toBe(0);
    expect(zero!.mrr).toBe(0);
    expect(zero!.ndcg).toBe(0);

    // Rank-2 hit with partial Recall (1 of 2 found)
    const rank2Partial = computeIrMetricsForGranularity(
      hits,
      {
        documents: [
          { documentId: "d2", grade: 1 },
          { documentId: "d99", grade: 1 },
        ],
        pages: [],
        chunks: [],
      },
      "document",
      3,
    );
    expect(rank2Partial!.recall).toBeCloseTo(0.5, 6);
    expect(rank2Partial!.hitRate).toBe(1);
    expect(rank2Partial!.mrr).toBeCloseTo(0.5, 6);
    // DCG = 1/log2(3), IDCG = 1/log2(2) + 1/log2(3)
    const expectedNdcgRank2 =
      (1 / Math.log2(3)) / (1 / Math.log2(2) + 1 / Math.log2(3));
    expect(rank2Partial!.ndcg).toBeCloseTo(expectedNdcgRank2, 6);

    // Rank-3 hit
    const rank3 = computeIrMetricsForGranularity(
      hits,
      {
        documents: [{ documentId: "d3", grade: 1 }],
        pages: [],
        chunks: [],
      },
      "document",
      3,
    );
    expect(rank3!.recall).toBeCloseTo(1.0, 6);
    expect(rank3!.mrr).toBeCloseTo(1 / 3, 6);
    expect(rank3!.ndcg).toBeCloseTo(1 / Math.log2(4), 6);
  });

  it("computes graded nDCG@K accurately", () => {
    // Ground truth: dA grade 3, dB grade 2, dC grade 1
    // Retrieved order: [dC (rel=1), dA (rel=3), dX (rel=0), dB (rel=2)] at K=4
    const grades = new Map<string, number>([
      ["dA", 3],
      ["dB", 2],
      ["dC", 1],
    ]);
    const ndcg = computeNdcgAtK(["dC", "dA", "dX", "dB"], grades, 4);

    const dcg =
      (Math.pow(2, 1) - 1) / Math.log2(2) +
      (Math.pow(2, 3) - 1) / Math.log2(3) +
      0 +
      (Math.pow(2, 2) - 1) / Math.log2(5);
    const idcg =
      (Math.pow(2, 3) - 1) / Math.log2(2) +
      (Math.pow(2, 2) - 1) / Math.log2(3) +
      (Math.pow(2, 1) - 1) / Math.log2(4);

    expect(ndcg).toBeCloseTo(dcg / idcg, 6);
  });

  it("deduplicates document, page (page_spans vs fallback), and chunk hits and never mixes granularities", () => {
    const duplicateDocHits = [
      makeHit({
        rank: 1,
        chunk_id: "c1",
        document_id: "d1",
        page_start: 1,
        page_end: 5,
        page_spans: [
          { document_page_id: "p2", page_number: 2, char_start: 0, char_end: 10 },
          { document_page_id: "p4", page_number: 4, char_start: 0, char_end: 10 },
        ],
      }),
      makeHit({
        rank: 2,
        chunk_id: "c2",
        document_id: "d1",
        page_start: 2,
        page_end: 2,
        page_spans: [
          { document_page_id: "p2", page_number: 2, char_start: 10, char_end: 30 },
        ],
      }),
      makeHit({
        rank: 3,
        chunk_id: "c3",
        document_id: "d2",
        page_start: 6,
        page_end: 7,
        page_spans: [], // fallback to page_start..page_end
      }),
    ];

    // Exact page_spans used when present (pages 2 and 4, NOT 1..5); fallback used when empty (6, 7)
    expect(extractHitPageNumbers(duplicateDocHits[0]!)).toEqual([2, 4]);
    expect(extractHitPageNumbers(duplicateDocHits[2]!)).toEqual([6, 7]);

    // Document deduplication prevents multiple chunks from d1 inflating recall > 1 or DCG
    expect(extractDeduplicatedKeysAtK(duplicateDocHits, "document", 3)).toEqual([
      "d1",
      "d2",
    ]);
    // Page deduplication by first-seen rank, bounded to K=3
    expect(extractDeduplicatedKeysAtK(duplicateDocHits, "page", 3)).toEqual([
      "d1::p2",
      "d1::p4",
      "d2::p6",
    ]);
    expect(extractDeduplicatedKeysAtK(duplicateDocHits, "chunk", 3)).toEqual([
      "c1",
      "c2",
      "c3",
    ]);

    // Granularities remain strictly separate: only document labelled -> page & chunk are null
    const evalAll = evaluateHitsAllGranularities(
      duplicateDocHits,
      {
        documents: [{ documentId: "d1", grade: 1 }],
        pages: [],
        chunks: [],
      },
      3,
    );
    expect(evalAll.document?.recall).toBe(1);
    expect(evalAll.document?.ndcg).toBe(1);
    expect(evalAll.page).toBeNull();
    expect(evalAll.chunk).toBeNull();
  });

  it("handles empty hits, unlabelled queries, mixed aggregation, Jaccard@K, and latency percentiles", () => {
    // Empty hits with label -> 0 (not null)
    const emptyHitsLabelled = computeIrMetricsForGranularity(
      [],
      { documents: [{ documentId: "d1", grade: 1 }], pages: [], chunks: [] },
      "document",
      5,
    );
    expect(emptyHitsLabelled!.recall).toBe(0);
    expect(emptyHitsLabelled!.mrr).toBe(0);
    expect(emptyHitsLabelled!.ndcg).toBe(0);

    // Unlabelled query -> null
    expect(
      computeIrMetricsForGranularity(
        [makeHit()],
        createEmptyRelevanceLabels(),
        "document",
        5,
      ),
    ).toBeNull();

    // Jaccard@K
    const hitsA = [
      makeHit({ rank: 1, chunk_id: "c1" }),
      makeHit({ rank: 2, chunk_id: "c2" }),
    ];
    const hitsB = [
      makeHit({ rank: 1, chunk_id: "c2" }),
      makeHit({ rank: 2, chunk_id: "c3" }),
    ];
    expect(computeJaccardAtK(hitsA, hitsB, 2)).toBeCloseTo(1 / 3, 6);
    expect(computeJaccardAtK([], [], 5)).toBe(1);
    expect(computeJaccardAtK(hitsA, hitsA, 2)).toBe(1);

    // Nearest-rank percentiles
    expect(computeLatencySummary([])).toBeNull();
    const single = computeLatencySummary([42]);
    expect(single).toEqual({
      count: 1,
      meanMs: 42,
      medianMs: 42,
      p95Ms: 42,
      minMs: 42,
      maxMs: 42,
    });
    const twenty = Array.from({ length: 20 }, (_, i) => (i + 1) * 10); // 10..200
    expect(nearestRankPercentile(twenty, 0.5)).toBe(100);
    expect(nearestRankPercentile(twenty, 0.95)).toBe(190);
    const latSummary = computeLatencySummary([...twenty].reverse());
    expect(latSummary!.meanMs).toBeCloseTo(105, 6);
    expect(latSummary!.medianMs).toBe(100);
    expect(latSummary!.p95Ms).toBe(190);

    // Mixed labelled/unlabelled + error/cancelled latency exclusion in aggregateEvaluationRun
    const run: EvaluationRunSnapshot = {
      runId: 1,
      armA: { ...DEFAULT_ARM_A },
      armB: { ...DEFAULT_ARM_B },
      topK: 5,
      documentIds: [],
      warmupEnabled: false,
      warmupWarning: null,
      includeQa: false,
      startedAt: "2027-01-01T00:00:00Z",
      queries: [
        {
          id: "q1",
          query: "labelled query",
          relevance: {
            documents: [{ documentId: "d1", grade: 1 }],
            pages: [],
            chunks: [],
          },
        },
        {
          id: "q2",
          query: "unlabelled query",
          relevance: createEmptyRelevanceLabels(),
        },
        {
          id: "q3",
          query: "failed arm A query",
          relevance: {
            documents: [{ documentId: "d1", grade: 1 }],
            pages: [],
            chunks: [],
          },
        },
      ],
    };

    const results: QueryEvaluationResult[] = [
      {
        queryId: "q1",
        query: "labelled query",
        executionOrder: "A_THEN_B",
        armA: {
          status: "success",
          latencyMs: 50,
          response: {
            query: "labelled query",
            mode: "semantic",
            top_k: 5,
            total_results: 1,
            reranked: false,
            rerank_model: null,
            results: [makeHit({ document_id: "d2", chunk_id: "c2" })],
          },
        },
        armB: {
          status: "success",
          latencyMs: 120,
          response: {
            query: "labelled query",
            mode: "hybrid",
            top_k: 5,
            total_results: 1,
            reranked: true,
            rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
            results: [makeHit({ document_id: "d1", chunk_id: "c1" })],
          },
        },
        qaA: { status: "not_run" },
        qaB: { status: "not_run" },
        humanRatingA: createEmptyHumanRating(),
        humanRatingB: createEmptyHumanRating(),
      },
      {
        queryId: "q2",
        query: "unlabelled query",
        executionOrder: "B_THEN_A",
        armA: {
          status: "success",
          latencyMs: 70,
          response: {
            query: "unlabelled query",
            mode: "semantic",
            top_k: 5,
            total_results: 1,
            reranked: false,
            rerank_model: null,
            results: [makeHit({ document_id: "d1", chunk_id: "c1" })],
          },
        },
        armB: { status: "cancelled" },
        qaA: { status: "not_run" },
        qaB: { status: "not_run" },
        humanRatingA: createEmptyHumanRating(),
        humanRatingB: createEmptyHumanRating(),
      },
      {
        queryId: "q3",
        query: "failed arm A query",
        executionOrder: "A_THEN_B",
        armA: {
          status: "error",
          errorMessage: "Server error",
          errorCode: "retrieval_failed",
          httpStatus: 500,
        },
        armB: {
          status: "success",
          latencyMs: 140,
          response: {
            query: "failed arm A query",
            mode: "hybrid",
            top_k: 5,
            total_results: 1,
            reranked: true,
            rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
            results: [makeHit({ document_id: "d1", chunk_id: "c1" })],
          },
        },
        qaA: { status: "not_run" },
        qaB: { status: "not_run" },
        humanRatingA: createEmptyHumanRating(),
        humanRatingB: createEmptyHumanRating(),
      },
    ];

    const agg = aggregateEvaluationRun(run, results);
    // Arm A: 2 succeeded (q1, q2), 1 failed (q3); only q1 is labelled & succeeded
    expect(agg.armA.succeededCount).toBe(2);
    expect(agg.armA.failedCount).toBe(1);
    expect(agg.armA.latency?.count).toBe(2);
    expect(agg.armA.latency?.meanMs).toBe(60);
    expect(agg.armA.byGranularity.document.labelledCount).toBe(1);
    expect(agg.armA.byGranularity.document.meanRecall).toBe(0);
    expect(agg.armA.byGranularity.page.meanRecall).toBeNull();

    // Arm B: 2 succeeded (q1, q3), 1 cancelled (q2); both q1 & q3 are labelled
    expect(agg.armB.succeededCount).toBe(2);
    expect(agg.armB.cancelledCount).toBe(1);
    expect(agg.armB.latency?.count).toBe(2);
    expect(agg.armB.latency?.meanMs).toBe(130);
    expect(agg.armB.byGranularity.document.labelledCount).toBe(2);
    expect(agg.armB.byGranularity.document.meanRecall).toBe(1);
    // Combined distinct labelled succeeded queries across both arms: q1 + q3 = 2 (no double-counting!)
    expect(agg.labelledQueryCounts.document).toBe(2);
    expect(agg.labelledQueryCounts.page).toBe(0);
    expect(agg.labelledQueryCounts.chunk).toBe(0);
    expect(agg.overlapCount).toBe(1); // Only q1 succeeded in both arms
    expect(agg.meanJaccardAtK).toBe(0);
  });

  it("serializes, parses, and strictly validates versioned JSON suites including UUIDs and 1-3 grade bounds", () => {
    const docUuid = "11111111-1111-1111-1111-111111111111";
    const chunkUuid = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa";

    const serialized = serializeEvaluationSuite([
      {
        id: "q-1",
        query: "What attention mechanism is used?",
        relevance: {
          documents: [{ documentId: docUuid, grade: 2 }],
          pages: [{ documentId: docUuid, pageNumber: 3, grade: 1 }],
          chunks: [{ chunkId: chunkUuid, grade: 3 }],
        },
      },
    ]);

    const reparsed = parseEvaluationSuiteJson(JSON.stringify(serialized));
    expect(reparsed).toHaveLength(1);
    expect(reparsed[0]?.relevance.documents).toEqual([
      { documentId: docUuid, grade: 2 },
    ]);
    expect(reparsed[0]?.relevance.pages).toEqual([
      { documentId: docUuid, pageNumber: 3, grade: 1 },
    ]);
    expect(reparsed[0]?.relevance.chunks).toEqual([
      { chunkId: chunkUuid, grade: 3 },
    ]);

    // Uppercase UUIDs normalize to lowercase
    const upperParsed = parseEvaluationSuiteJson(
      JSON.stringify({
        version: 1,
        queries: [
          {
            query: "Case test",
            relevant_documents: [docUuid.toUpperCase()],
            relevant_chunks: [{ chunk_id: chunkUuid.toUpperCase(), grade: 1 }],
          },
        ],
      }),
    );
    expect(upperParsed[0]?.relevance.documents[0]?.documentId).toBe(docUuid);
    expect(upperParsed[0]?.relevance.chunks[0]?.chunkId).toBe(chunkUuid);

    // Invalid JSON / malformed schemas / invalid UUIDs / out-of-range grades
    expect(() => parseEvaluationSuiteJson("{not valid json")).toThrow(
      /Invalid JSON/i,
    );
    expect(() => parseEvaluationSuiteJson(JSON.stringify([]))).toThrow(
      /JSON object/i,
    );
    expect(() =>
      parseEvaluationSuiteJson(JSON.stringify({ version: 2, queries: [] })),
    ).toThrow(/Unsupported suite schema version/i);
    expect(() =>
      parseEvaluationSuiteJson(JSON.stringify({ version: 1, queries: [] })),
    ).toThrow(/at least 1 query/i);
    expect(() =>
      parseEvaluationSuiteJson(
        JSON.stringify({
          version: 1,
          queries: Array.from(
            { length: MAX_EVALUATION_QUERIES + 1 },
            (_, i) => ({ query: `q ${i}` }),
          ),
        }),
      ),
    ).toThrow(/50 queries/i);
    expect(() =>
      parseEvaluationSuiteJson(
        JSON.stringify({
          version: 1,
          queries: [{ query: "   " }],
        }),
      ),
    ).toThrow(/non-empty string/i);
    expect(() =>
      parseEvaluationSuiteJson(
        JSON.stringify({
          version: 1,
          queries: [
            {
              query: "valid",
              relevant_documents: ["not-a-uuid"],
            },
          ],
        }),
      ),
    ).toThrow(/valid UUID/i);
    expect(() =>
      parseEvaluationSuiteJson(
        JSON.stringify({
          version: 1,
          queries: [
            {
              query: "valid",
              relevant_chunks: [{ chunk_id: "chunk-9", grade: 1 }],
            },
          ],
        }),
      ),
    ).toThrow(/valid UUID/i);
    expect(() =>
      parseEvaluationSuiteJson(
        JSON.stringify({
          version: 1,
          queries: [
            {
              query: "valid",
              relevant_pages: [{ document_id: docUuid, page_number: 0 }],
            },
          ],
        }),
      ),
    ).toThrow(/safe positive integer/i);
    expect(() =>
      parseEvaluationSuiteJson(
        JSON.stringify({
          version: 1,
          queries: [
            {
              query: "valid",
              relevant_pages: [
                { document_id: docUuid, page_number: Number.MAX_SAFE_INTEGER + 1 },
              ],
            },
          ],
        }),
      ),
    ).toThrow(/safe positive integer/i);
    // Valid safe page boundaries: 1, 500, Number.MAX_SAFE_INTEGER
    const safePagesParsed = parseEvaluationSuiteJson(
      JSON.stringify({
        version: 1,
        queries: [
          {
            query: "Safe page bounds",
            relevant_pages: [
              { document_id: docUuid, page_number: 1, grade: 1 },
              { document_id: docUuid, page_number: 500, grade: 2 },
              {
                document_id: docUuid,
                page_number: Number.MAX_SAFE_INTEGER,
                grade: 3,
              },
            ],
          },
        ],
      }),
    );
    expect(safePagesParsed[0]?.relevance.pages.map((p) => p.pageNumber)).toEqual([
      1,
      500,
      Number.MAX_SAFE_INTEGER,
    ]);
    // parseSafePageNumberInput boundary tests (no silent rounding or truncation)
    expect(parseSafePageNumberInput("1")).toBe(1);
    expect(parseSafePageNumberInput("500")).toBe(500);
    expect(parseSafePageNumberInput(String(Number.MAX_SAFE_INTEGER))).toBe(
      Number.MAX_SAFE_INTEGER,
    );
    expect(parseSafePageNumberInput("")).toBeNull();
    expect(parseSafePageNumberInput("0")).toBeNull();
    expect(parseSafePageNumberInput("-2")).toBeNull();
    expect(parseSafePageNumberInput("2.5")).toBeNull();
    expect(parseSafePageNumberInput("abc")).toBeNull();
    expect(parseSafePageNumberInput("9007199254740992")).toBeNull();
    expect(parseSafePageNumberInput("99999999999999999999")).toBeNull();

    // Invalid grade types and bounds: 0, 4, 1.5, "2", true
    for (const badGrade of [0, 4, 1.5, "2", true] as unknown[]) {
      expect(() =>
        parseEvaluationSuiteJson(
          JSON.stringify({
            version: 1,
            queries: [
              {
                query: "valid",
                relevant_documents: [{ document_id: docUuid, grade: badGrade }],
              },
            ],
          }),
        ),
      ).toThrow(/between 1 and 3/i);
    }
  });

  it("detects relevance label changes in hasEvaluationSetupChanged and exports cancelled QA states in CSV", () => {
    const doc1 = "11111111-1111-1111-1111-111111111111";
    const doc2 = "22222222-2222-2222-2222-222222222222";

    expect(
      areRelevanceLabelsEqual(
        {
          documents: [
            { documentId: doc1, grade: 1 },
            { documentId: doc2, grade: 2 },
          ],
          pages: [],
          chunks: [],
        },
        {
          documents: [
            { documentId: doc2, grade: 2 },
            { documentId: doc1, grade: 1 },
          ],
          pages: [],
          chunks: [],
        },
      ),
    ).toBe(true);

    expect(
      areRelevanceLabelsEqual(
        { documents: [{ documentId: doc1, grade: 1 }], pages: [], chunks: [] },
        { documents: [{ documentId: doc1, grade: 2 }], pages: [], chunks: [] },
      ),
    ).toBe(false);

    const run: EvaluationRunSnapshot = {
      runId: 1,
      armA: { ...DEFAULT_ARM_A },
      armB: { ...DEFAULT_ARM_B },
      topK: 10,
      documentIds: [],
      warmupEnabled: false,
      warmupWarning: null,
      includeQa: true,
      startedAt: "2027-01-01T00:00:00Z",
      queries: [
        {
          id: "q1",
          query: "Test query",
          relevance: {
            documents: [{ documentId: doc1, grade: 1 }],
            pages: [],
            chunks: [],
          },
        },
      ],
    };

    // Identical labels -> unchanged
    expect(
      hasEvaluationSetupChanged(run, {
        armA: { ...DEFAULT_ARM_A },
        armB: { ...DEFAULT_ARM_B },
        topK: 10,
        documentIds: [],
        warmupEnabled: false,
        includeQa: true,
        queries: [
          {
            id: "q1",
            query: "Test query",
            relevance: {
              documents: [{ documentId: doc1, grade: 1 }],
              pages: [],
              chunks: [],
            },
          },
        ],
      }),
    ).toBe(false);

    // Different label grade -> changed
    expect(
      hasEvaluationSetupChanged(run, {
        armA: { ...DEFAULT_ARM_A },
        armB: { ...DEFAULT_ARM_B },
        topK: 10,
        documentIds: [],
        warmupEnabled: false,
        includeQa: true,
        queries: [
          {
            id: "q1",
            query: "Test query",
            relevance: {
              documents: [{ documentId: doc1, grade: 3 }],
              pages: [],
              chunks: [],
            },
          },
        ],
      }),
    ).toBe(true);

    // Cancelled retrieval & QA statuses serialize accurately in CSV and summary
    const cancelledRow: QueryEvaluationResult = {
      queryId: "q1",
      query: "Test query",
      executionOrder: "A_THEN_B",
      armA: { status: "cancelled" },
      armB: { status: "cancelled" },
      qaA: { status: "cancelled" },
      qaB: { status: "cancelled" },
      humanRatingA: createEmptyHumanRating(),
      humanRatingB: createEmptyHumanRating(),
    };
    const csv = exportEvaluationResultsToCsv(run, [cancelledRow], "document");
    const [headerLine, dataLine] = csv.split("\n");
    const headers = headerLine!.split(",");
    const values = dataLine!.split(",");
    expect(values[headers.indexOf("arm_a_status")]).toBe("cancelled");
    expect(values[headers.indexOf("arm_b_status")]).toBe("cancelled");
    expect(values[headers.indexOf("qa_a_status")]).toBe("cancelled");
    expect(values[headers.indexOf("qa_b_status")]).toBe("cancelled");

    const agg = aggregateEvaluationRun(run, [
      {
        ...cancelledRow,
        qaA: { status: "idle" },
        qaB: { status: "loading" },
      },
    ]);
    expect(agg.armA.qa.idleCount).toBe(1);
    expect(agg.armB.qa.loadingCount).toBe(1);
  });

  it("safely escapes CSV fields and neutralizes spreadsheet formula injection", () => {
    expect(escapeCsvCell("=SUM(A1:A5)")).toBe("'=SUM(A1:A5)");
    expect(escapeCsvCell("+cmd|' /C calc'!A0")).toBe("'+cmd|' /C calc'!A0");
    expect(escapeCsvCell("-2+3")).toBe("'-2+3");
    expect(escapeCsvCell("@HYPERLINK(\"http://evil\")")).toBe(
      "\"'@HYPERLINK(\"\"http://evil\"\")\"",
    );
    expect(escapeCsvCell("  =1+1")).toBe("'  =1+1");
    expect(escapeCsvCell("plain, with \"quotes\"")).toBe(
      "\"plain, with \"\"quotes\"\"\"",
    );
    expect(escapeCsvCell(0.875)).toBe("0.875");
    expect(escapeCsvCell(null)).toBe("");

    const run: EvaluationRunSnapshot = {
      runId: 1,
      armA: { ...DEFAULT_ARM_A },
      armB: { ...DEFAULT_ARM_B },
      topK: 5,
      documentIds: [],
      warmupEnabled: false,
      warmupWarning: null,
      includeQa: false,
      startedAt: "2027-01-01T00:00:00Z",
      queries: [
        {
          id: "q1",
          query: "=HYPERLINK(\"http://example.com\"), test",
          relevance: createEmptyRelevanceLabels(),
        },
      ],
    };
    const csv = exportEvaluationResultsToCsv(
      run,
      [
        {
          queryId: "q1",
          query: "=HYPERLINK(\"http://example.com\"), test",
          executionOrder: "A_THEN_B",
          armA: { status: "idle" },
          armB: { status: "idle" },
          qaA: { status: "not_run" },
          qaB: { status: "not_run" },
          humanRatingA: createEmptyHumanRating(),
          humanRatingB: createEmptyHumanRating(),
        },
      ],
      "document",
    );
    const dataLine = csv.split("\n")[1]!;
    expect(dataLine).toContain("\"'=HYPERLINK(\"\"http://example.com\"\"), test\"");
  });
});
