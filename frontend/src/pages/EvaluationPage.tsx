import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity } from "lucide-react";
import { ApiError, isAbortError } from "../api/client";
import { listDocuments } from "../api/documents";
import { askQuestion } from "../api/qa";
import { searchDocuments } from "../api/retrieval";
import { StatusBadge } from "../components/common/StatusBadge";
import { EvaluationQueryBreakdown } from "../components/evaluation/EvaluationQueryBreakdown";
import { EvaluationSetupPanel } from "../components/evaluation/EvaluationSetupPanel";
import { EvaluationSummaryCards } from "../components/evaluation/EvaluationSummaryCards";
import { PageHeader } from "../components/layout/PageHeader";
import { API_LIMITS, type DocumentDetailResponse } from "../types/api";
import {
  aggregateEvaluationRun,
  cloneRelevanceLabels,
  createEmptyHumanRating,
  createEmptyRelevanceLabels,
  DEFAULT_ARM_A,
  DEFAULT_ARM_B,
  DEFAULT_EVALUATION_TOP_K,
  exportEvaluationResultsToCsv,
  exportEvaluationResultsToJson,
  formatEvaluationApiError,
  getEffectiveMaxTopK,
  hasEvaluationSetupChanged,
  MAX_EVALUATION_QUERIES,
  serializeEvaluationSuite,
  type EvaluationArmConfig,
  type EvaluationQueryCase,
  type EvaluationRunSnapshot,
  type HumanQaRating,
  type QueryEvaluationResult,
  type QueryRelevanceLabels,
  type RelevanceGranularity,
} from "../utils/evaluation";

function downloadTextFile(
  filename: string,
  content: string,
  mimeType: string,
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export function EvaluationPage() {
  // Document catalog state
  const [documents, setDocuments] = useState<DocumentDetailResponse[]>([]);
  const [totalDocuments, setTotalDocuments] = useState(0);
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const docsControllerRef = useRef<AbortController | null>(null);
  const docsSeqRef = useRef(0);

  // Evaluation setup state
  const [armA, setArmA] = useState<EvaluationArmConfig>(() => ({
    ...DEFAULT_ARM_A,
  }));
  const [armB, setArmB] = useState<EvaluationArmConfig>(() => ({
    ...DEFAULT_ARM_B,
  }));
  const [topK, setTopK] = useState<number>(DEFAULT_EVALUATION_TOP_K);
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<string[]>([]);
  const [warmupEnabled, setWarmupEnabled] = useState<boolean>(false);
  const [includeQa, setIncludeQa] = useState<boolean>(false);

  const queryCounterRef = useRef(1);
  const [queries, setQueries] = useState<EvaluationQueryCase[]>(() => [
    {
      id: "eval-q-1",
      query: "",
      relevance: createEmptyRelevanceLabels(),
    },
  ]);

  // Frozen run & results state
  const [run, setRun] = useState<EvaluationRunSnapshot | null>(null);
  const [results, setResults] = useState<QueryEvaluationResult[]>([]);
  const [selectedGranularity, setSelectedGranularity] =
    useState<RelevanceGranularity>("document");
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [progressLabel, setProgressLabel] = useState<string>("");
  const [announcement, setAnnouncement] = useState<string>("");

  // Cancellation, concurrency & mount refs
  const isMountedRef = useRef(true);
  const isRunningRef = useRef(false);
  const queriesRef = useRef<EvaluationQueryCase[]>(queries);
  queriesRef.current = queries;
  const runRef = useRef<EvaluationRunSnapshot | null>(null);
  runRef.current = run;
  const runSeqRef = useRef(0);
  const evalControllerRef = useRef<AbortController | null>(null);

  const loadDocuments = useCallback(async () => {
    docsControllerRef.current?.abort();
    const controller = new AbortController();
    docsControllerRef.current = controller;
    const seq = ++docsSeqRef.current;

    setIsLoadingDocuments(true);
    setDocumentsError(null);

    try {
      const response = await listDocuments({
        limit: API_LIMITS.maxDocumentListLimit,
        offset: 0,
        signal: controller.signal,
      });
      if (
        !isMountedRef.current ||
        controller.signal.aborted ||
        docsSeqRef.current !== seq
      ) {
        return;
      }
      setDocuments(response.items);
      setTotalDocuments(response.total);
      const validIndexedIds = new Set(
        response.items
          .filter((doc) => doc.status === "completed" && doc.is_indexed)
          .map((doc) => doc.id),
      );
      setSelectedDocumentIds((prev) =>
        prev.filter((id) => validIndexedIds.has(id)),
      );
    } catch (error) {
      if (
        !isMountedRef.current ||
        isAbortError(error) ||
        controller.signal.aborted ||
        docsSeqRef.current !== seq
      ) {
        return;
      }
      setDocumentsError(
        error instanceof ApiError
          ? error.detail
          : "Unable to load available documents.",
      );
    } finally {
      if (
        isMountedRef.current &&
        !controller.signal.aborted &&
        docsSeqRef.current === seq
      ) {
        setIsLoadingDocuments(false);
      }
    }
  }, []);

  useEffect(() => {
    isMountedRef.current = true;
    void loadDocuments();
    return () => {
      isMountedRef.current = false;
      docsControllerRef.current?.abort();
      evalControllerRef.current?.abort();
      evalControllerRef.current = null;
      runSeqRef.current += 1;
      isRunningRef.current = false;
    };
  }, [loadDocuments]);

  const handleChangeArmA = useCallback(
    (next: EvaluationArmConfig) => {
      setArmA(next);
      const nextMax = getEffectiveMaxTopK(next, armB);
      setTopK((prev) => Math.min(prev, nextMax));
    },
    [armB],
  );

  const handleChangeArmB = useCallback(
    (next: EvaluationArmConfig) => {
      setArmB(next);
      const nextMax = getEffectiveMaxTopK(armA, next);
      setTopK((prev) => Math.min(prev, nextMax));
    },
    [armA],
  );

  const handleAddQuery = useCallback((queryText = "") => {
    const current = queriesRef.current;
    if (current.length >= MAX_EVALUATION_QUERIES) return;

    const existingIds = new Set(current.map((q) => q.id));
    if (runRef.current) {
      for (const rq of runRef.current.queries) {
        existingIds.add(rq.id);
      }
    }

    let nextCounter = queryCounterRef.current + 1;
    let candidate = `eval-q-${nextCounter}`;
    while (existingIds.has(candidate)) {
      nextCounter += 1;
      candidate = `eval-q-${nextCounter}`;
    }
    queryCounterRef.current = nextCounter;

    const newCase: EvaluationQueryCase = {
      id: candidate,
      query: queryText,
      relevance: createEmptyRelevanceLabels(),
    };

    queriesRef.current = [...current, newCase];
    setQueries((prev) => {
      if (prev.length >= MAX_EVALUATION_QUERIES) return prev;
      if (prev.some((q) => q.id === newCase.id)) return prev;
      return [...prev, newCase];
    });
  }, []);

  const handleUpdateQueryText = useCallback((queryId: string, text: string) => {
    setQueries((prev) =>
      prev.map((item) =>
        item.id === queryId ? { ...item, query: text } : item,
      ),
    );
  }, []);

  // Setup panel label edits synchronize with the active run when the query text
  // has not changed (Case A), and stay isolated to the editable suite when the
  // query text has changed since the run (Case B).
  const handleUpdateSetupQueryLabels = useCallback(
    (
      queryId: string,
      updater: (prev: QueryRelevanceLabels) => QueryRelevanceLabels,
    ) => {
      const setupQuery = queriesRef.current.find((q) => q.id === queryId);
      const runQuery = runRef.current?.queries.find((q) => q.id === queryId);
      const setupText = setupQuery?.query.trim() ?? null;
      const shouldSyncRun = Boolean(
        setupText !== null &&
          runQuery &&
          runQuery.query.trim() === setupText,
      );

      setQueries((prev) =>
        prev.map((item) =>
          item.id === queryId
            ? { ...item, relevance: updater(item.relevance) }
            : item,
        ),
      );

      if (shouldSyncRun && setupText !== null) {
        setRun((prevRun) => {
          if (!prevRun) return prevRun;
          const target = prevRun.queries.find((q) => q.id === queryId);
          if (!target || target.query.trim() !== setupText) {
            return prevRun;
          }
          return {
            ...prevRun,
            queries: prevRun.queries.map((q) =>
              q.id === queryId
                ? { ...q, relevance: cloneRelevanceLabels(updater(q.relevance)) }
                : q,
            ),
          };
        });
      }
    },
    [],
  );

  // Live 1-click annotations in the breakdown update the active frozen run
  // and sync back to the editable setup suite only if the query text still matches.
  const handleUpdateRunQueryLabels = useCallback(
    (
      queryId: string,
      updater: (prev: QueryRelevanceLabels) => QueryRelevanceLabels,
    ) => {
      const matchedRunQueryText =
        runRef.current?.queries.find((q) => q.id === queryId)?.query.trim() ??
        null;
      setRun((prevRun) => {
        if (!prevRun) return prevRun;
        if (!prevRun.queries.some((q) => q.id === queryId)) return prevRun;
        return {
          ...prevRun,
          queries: prevRun.queries.map((q) =>
            q.id === queryId ? { ...q, relevance: updater(q.relevance) } : q,
          ),
        };
      });
      if (matchedRunQueryText !== null) {
        setQueries((prev) =>
          prev.map((item) => {
            if (item.id !== queryId) return item;
            if (item.query.trim() !== matchedRunQueryText) {
              return item;
            }
            return {
              ...item,
              relevance: cloneRelevanceLabels(updater(item.relevance)),
            };
          }),
        );
      }
    },
    [],
  );

  const handleRemoveQuery = useCallback((queryId: string) => {
    setQueries((prev) => {
      if (prev.length <= 1) return prev;
      return prev.filter((item) => item.id !== queryId);
    });
  }, []);

  const handleImportSuite = useCallback((imported: EvaluationQueryCase[]) => {
    queriesRef.current = imported;
    setQueries(imported);
    setAnnouncement(`Imported ${imported.length} evaluation queries.`);
  }, []);

  const handleExportSuite = useCallback(() => {
    const valid = queries.filter((q) => q.query.trim().length > 0);
    if (valid.length === 0) return;
    const payload = serializeEvaluationSuite(valid);
    downloadTextFile(
      "researchpilot-evaluation-suite.json",
      JSON.stringify(payload, null, 2),
      "application/json",
    );
  }, [queries]);

  const effectiveTopK = Math.min(topK, getEffectiveMaxTopK(armA, armB));

  const hasSetupChanged = useMemo(() => {
    const validCurrent = queries.filter((q) => q.query.trim().length > 0);
    return hasEvaluationSetupChanged(run, {
      armA,
      armB,
      topK: effectiveTopK,
      documentIds: selectedDocumentIds,
      warmupEnabled,
      includeQa,
      queries: validCurrent,
    });
  }, [
    run,
    armA,
    armB,
    effectiveTopK,
    selectedDocumentIds,
    warmupEnabled,
    includeQa,
    queries,
  ]);

  const summary = useMemo(() => {
    if (!run) return null;
    return aggregateEvaluationRun(run, results);
  }, [run, results]);

  const handleRunEvaluation = useCallback(async () => {
    if (isRunningRef.current) {
      return;
    }

    if (queries.some((q) => q.query.trim().length > API_LIMITS.maxQueryLength)) {
      return;
    }

    const validQueries = queries
      .filter((q) => q.query.trim().length > 0)
      .slice(0, MAX_EVALUATION_QUERIES)
      .map((q) => ({
        id: q.id,
        query: q.query.trim(),
        relevance: cloneRelevanceLabels(q.relevance),
      }));

    if (validQueries.length === 0) {
      return;
    }

    evalControllerRef.current?.abort();
    const controller = new AbortController();
    evalControllerRef.current = controller;
    const runId = ++runSeqRef.current;
    isRunningRef.current = true;
    setIsRunning(true);

    const snapshot: EvaluationRunSnapshot = {
      runId,
      armA: { ...armA },
      armB: { ...armB },
      topK: effectiveTopK,
      documentIds: [...selectedDocumentIds],
      warmupEnabled,
      warmupWarning: null,
      includeQa,
      queries: validQueries,
      startedAt: new Date().toISOString(),
    };

    const initialQaState = includeQa
      ? ({ status: "idle" } as const)
      : ({ status: "not_run" } as const);

    const initialResults: QueryEvaluationResult[] = validQueries.map(
      (q, idx) => ({
        queryId: q.id,
        query: q.query,
        executionOrder: idx % 2 === 0 ? "A_THEN_B" : "B_THEN_A",
        armA: { status: "idle" },
        armB: { status: "idle" },
        qaA: initialQaState,
        qaB: initialQaState,
        humanRatingA: createEmptyHumanRating(),
        humanRatingB: createEmptyHumanRating(),
      }),
    );

    setRun(snapshot);
    setResults(initialResults);
    setProgressLabel(
      warmupEnabled
        ? "Warming up arms (unmeasured)…"
        : `Running 0 / ${validQueries.length}`,
    );
    setAnnouncement(
      `Starting sequential evaluation across ${validQueries.length} queries.`,
    );

    const isStale = () =>
      !isMountedRef.current ||
      controller.signal.aborted ||
      runSeqRef.current !== runId;

    const docScopePayload =
      snapshot.documentIds.length > 0
        ? { document_ids: snapshot.documentIds }
        : {};

    try {
      // Optional unmeasured warm-up (1 sequential call per arm)
      if (snapshot.warmupEnabled && validQueries[0]) {
        const warmupQuery = validQueries[0].query;
        for (const warmupArm of [snapshot.armA, snapshot.armB]) {
          if (isStale()) return;
          try {
            await searchDocuments(
              {
                query: warmupQuery,
                mode: warmupArm.mode,
                rerank: warmupArm.rerank,
                top_k: snapshot.topK,
                ...docScopePayload,
              },
              controller.signal,
            );
          } catch (error) {
            if (isStale() || isAbortError(error)) {
              return;
            }
            setRun((prev) =>
              prev && prev.runId === runId
                ? {
                    ...prev,
                    warmupWarning:
                      "One or more warm-up requests failed; measured timings may still include cold-start overhead.",
                  }
                : prev,
            );
          }
        }
      }

      // Strictly sequential evaluation (concurrency = 1) with alternating arm order
      for (let idx = 0; idx < validQueries.length; idx += 1) {
        if (isStale()) return;
        const queryCase = validQueries[idx]!;
        const armOrder: ReadonlyArray<"A" | "B"> =
          idx % 2 === 0 ? ["A", "B"] : ["B", "A"];

        setProgressLabel(`Query ${idx + 1} / ${validQueries.length}`);

        // Retrieval requests for Arm A and Arm B
        for (const armId of armOrder) {
          if (isStale()) return;
          const armConfig = armId === "A" ? snapshot.armA : snapshot.armB;
          const armField = armId === "A" ? "armA" : "armB";

          setResults((prev) =>
            prev.map((row) =>
              row.queryId === queryCase.id
                ? { ...row, [armField]: { status: "loading" } }
                : row,
            ),
          );

          const t0 = performance.now();
          try {
            const response = await searchDocuments(
              {
                query: queryCase.query,
                mode: armConfig.mode,
                rerank: armConfig.rerank,
                top_k: snapshot.topK,
                ...docScopePayload,
              },
              controller.signal,
            );
            const latencyMs = Math.max(0, performance.now() - t0);
            if (isStale()) return;

            setResults((prev) =>
              prev.map((row) =>
                row.queryId === queryCase.id
                  ? {
                      ...row,
                      [armField]: {
                        status: "success",
                        response,
                        latencyMs,
                      },
                    }
                  : row,
              ),
            );
          } catch (error) {
            if (isStale() || isAbortError(error)) {
              return;
            }
            const formatted = formatEvaluationApiError(error);
            setResults((prev) =>
              prev.map((row) =>
                row.queryId === queryCase.id
                  ? {
                      ...row,
                      [armField]: {
                        status: "error",
                        errorMessage: formatted.message,
                        errorCode: formatted.errorCode,
                        httpStatus: formatted.httpStatus,
                      },
                    }
                  : row,
              ),
            );
          }
        }

        // Optional End-to-End Grounded QA comparison (sequential, alternating arm order)
        if (snapshot.includeQa) {
          for (const armId of armOrder) {
            if (isStale()) return;
            const armConfig = armId === "A" ? snapshot.armA : snapshot.armB;
            const qaField = armId === "A" ? "qaA" : "qaB";

            setResults((prev) =>
              prev.map((row) =>
                row.queryId === queryCase.id
                  ? { ...row, [qaField]: { status: "loading" } }
                  : row,
              ),
            );

            const t0 = performance.now();
            try {
              const response = await askQuestion(
                {
                  question: queryCase.query,
                  mode: armConfig.mode,
                  rerank: armConfig.rerank,
                  top_k: snapshot.topK,
                  include_retrieved_chunks: true,
                  ...docScopePayload,
                },
                controller.signal,
              );
              const latencyMs = Math.max(0, performance.now() - t0);
              if (isStale()) return;

              setResults((prev) =>
                prev.map((row) =>
                  row.queryId === queryCase.id
                    ? {
                        ...row,
                        [qaField]: {
                          status: "success",
                          response,
                          latencyMs,
                        },
                      }
                    : row,
                ),
              );
            } catch (error) {
              if (isStale() || isAbortError(error)) {
                return;
              }
              const formatted = formatEvaluationApiError(error);
              setResults((prev) =>
                prev.map((row) =>
                  row.queryId === queryCase.id
                    ? {
                        ...row,
                        [qaField]: {
                          status: "error",
                          errorMessage: formatted.message,
                          errorCode: formatted.errorCode,
                          httpStatus: formatted.httpStatus,
                        },
                      }
                    : row,
                ),
              );
            }
          }
        }
      }
    } finally {
      if (isMountedRef.current && runSeqRef.current === runId) {
        evalControllerRef.current = null;
        isRunningRef.current = false;
        setIsRunning(false);
        setProgressLabel("Complete");
        setAnnouncement("Evaluation run complete.");
      }
    }
  }, [
    queries,
    armA,
    armB,
    effectiveTopK,
    selectedDocumentIds,
    warmupEnabled,
    includeQa,
  ]);

  const handleCancelRun = useCallback(() => {
    evalControllerRef.current?.abort();
    evalControllerRef.current = null;
    runSeqRef.current += 1;
    isRunningRef.current = false;
    setIsRunning(false);
    setProgressLabel("Cancelled");

    setResults((prev) =>
      prev.map((row) => ({
        ...row,
        armA:
          row.armA.status === "idle" || row.armA.status === "loading"
            ? { status: "cancelled" }
            : row.armA,
        armB:
          row.armB.status === "idle" || row.armB.status === "loading"
            ? { status: "cancelled" }
            : row.armB,
        qaA:
          row.qaA.status === "idle" || row.qaA.status === "loading"
            ? { status: "cancelled" }
            : row.qaA,
        qaB:
          row.qaB.status === "idle" || row.qaB.status === "loading"
            ? { status: "cancelled" }
            : row.qaB,
      })),
    );
    setAnnouncement("Evaluation cancelled. Completed results were preserved.");
  }, []);

  const handleClearResults = useCallback(() => {
    evalControllerRef.current?.abort();
    evalControllerRef.current = null;
    runSeqRef.current += 1;
    isRunningRef.current = false;
    setIsRunning(false);
    setRun(null);
    setResults([]);
    setProgressLabel("");
    setAnnouncement("Evaluation results cleared.");
  }, []);

  // Live 1-click relevance annotation handlers
  const handleToggleRelevantDocument = useCallback(
    (queryId: string, documentId: string) => {
      handleUpdateRunQueryLabels(queryId, (prev) => {
        const exists = prev.documents.some((d) => d.documentId === documentId);
        return {
          ...prev,
          documents: exists
            ? prev.documents.filter((d) => d.documentId !== documentId)
            : [...prev.documents, { documentId, grade: 1 }],
        };
      });
    },
    [handleUpdateRunQueryLabels],
  );

  const handleToggleRelevantPages = useCallback(
    (
      queryId: string,
      documentId: string,
      pageNumbers: readonly number[],
    ) => {
      if (pageNumbers.length === 0) return;
      handleUpdateRunQueryLabels(queryId, (prev) => {
        const pageSet = new Set(pageNumbers);
        const anyPresent = prev.pages.some(
          (p) => p.documentId === documentId && pageSet.has(p.pageNumber),
        );
        if (anyPresent) {
          return {
            ...prev,
            pages: prev.pages.filter(
              (p) => !(p.documentId === documentId && pageSet.has(p.pageNumber)),
            ),
          };
        }
        const existingKeys = new Set(
          prev.pages.map((p) => `${p.documentId}::p${p.pageNumber}`),
        );
        const additions = pageNumbers
          .filter((p) => !existingKeys.has(`${documentId}::p${p}`))
          .map((pageNumber) => ({ documentId, pageNumber, grade: 1 }));
        return {
          ...prev,
          pages: [...prev.pages, ...additions],
        };
      });
    },
    [handleUpdateRunQueryLabels],
  );

  const handleToggleRelevantChunk = useCallback(
    (queryId: string, chunkId: string) => {
      handleUpdateRunQueryLabels(queryId, (prev) => {
        const exists = prev.chunks.some((c) => c.chunkId === chunkId);
        return {
          ...prev,
          chunks: exists
            ? prev.chunks.filter((c) => c.chunkId !== chunkId)
            : [...prev.chunks, { chunkId, grade: 1 }],
        };
      });
    },
    [handleUpdateRunQueryLabels],
  );

  const handleUpdateHumanRating = useCallback(
    (queryId: string, arm: "A" | "B", patch: Partial<HumanQaRating>) => {
      const field = arm === "A" ? "humanRatingA" : "humanRatingB";
      setResults((prev) =>
        prev.map((row) =>
          row.queryId === queryId
            ? { ...row, [field]: { ...row[field], ...patch } }
            : row,
        ),
      );
    },
    [],
  );

  const handleExportResultsJson = useCallback(() => {
    if (!run || !summary) return;
    downloadTextFile(
      "researchpilot-evaluation-results.json",
      exportEvaluationResultsToJson(run, results, summary),
      "application/json",
    );
  }, [run, results, summary]);

  const handleExportResultsCsv = useCallback(() => {
    if (!run) return;
    downloadTextFile(
      `researchpilot-evaluation-${selectedGranularity}.csv`,
      exportEvaluationResultsToCsv(run, results, selectedGranularity),
      "text/csv;charset=utf-8",
    );
  }, [run, results, selectedGranularity]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Evaluation"
        description="Measure and compare Baseline (semantic) vs. Improved (hybrid + cross-encoder reranking) retrieval quality, client round-trip latency, and optional grounded QA telemetry."
        badge={
          <StatusBadge
            label={includeQa ? "Retrieval + Opt-In QA" : "LLM-Free Retrieval"}
            tone={includeQa ? "warning" : "accent"}
          />
        }
      />

      {/* Screen-reader announcements */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>

      <EvaluationSetupPanel
        documents={documents}
        totalDocuments={totalDocuments}
        isLoadingDocuments={isLoadingDocuments}
        documentsError={documentsError}
        onRefreshDocuments={() => void loadDocuments()}
        armA={armA}
        armB={armB}
        onChangeArmA={handleChangeArmA}
        onChangeArmB={handleChangeArmB}
        topK={topK}
        onChangeTopK={setTopK}
        selectedDocumentIds={selectedDocumentIds}
        onChangeSelectedDocumentIds={setSelectedDocumentIds}
        warmupEnabled={warmupEnabled}
        onChangeWarmupEnabled={setWarmupEnabled}
        includeQa={includeQa}
        onChangeIncludeQa={setIncludeQa}
        queries={queries}
        onAddQuery={handleAddQuery}
        onUpdateQueryText={handleUpdateQueryText}
        onUpdateQueryLabels={handleUpdateSetupQueryLabels}
        onRemoveQuery={handleRemoveQuery}
        onImportSuite={handleImportSuite}
        onExportSuite={handleExportSuite}
        isRunning={isRunning}
        hasRun={run !== null}
        hasSetupChanged={hasSetupChanged}
        onRun={() => void handleRunEvaluation()}
        onCancel={handleCancelRun}
        onClearResults={handleClearResults}
      />

      {run && summary ? (
        <>
          <EvaluationSummaryCards
            run={run}
            summary={summary}
            selectedGranularity={selectedGranularity}
            onChangeGranularity={setSelectedGranularity}
            isRunning={isRunning}
            progressLabel={progressLabel}
          />
          <EvaluationQueryBreakdown
            run={run}
            results={results}
            selectedGranularity={selectedGranularity}
            onToggleRelevantDocument={handleToggleRelevantDocument}
            onToggleRelevantPages={handleToggleRelevantPages}
            onToggleRelevantChunk={handleToggleRelevantChunk}
            onUpdateHumanRating={handleUpdateHumanRating}
            onExportResultsJson={handleExportResultsJson}
            onExportResultsCsv={handleExportResultsCsv}
          />
        </>
      ) : (
        <section
          aria-label="Evaluation results placeholder"
          className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white px-6 py-14 text-center"
        >
          <div className="flex h-12 w-12 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-indigo-600">
            <Activity className="h-5 w-5" aria-hidden="true" />
          </div>
          <h2 className="mt-3 text-sm font-semibold text-slate-900">
            Configure queries and run an A/B retrieval evaluation
          </h2>
          <p className="mt-1 max-w-lg text-xs leading-relaxed text-slate-500">
            Enter one or more queries (or import a versioned JSON suite) to
            compare Baseline vs. Improved retrieval sequentially. Attach
            ground-truth document, page, or chunk labels before or after running
            to measure Recall@K, Hit Rate@K, MRR@K, and nDCG@K.
          </p>
        </section>
      )}
    </div>
  );
}
