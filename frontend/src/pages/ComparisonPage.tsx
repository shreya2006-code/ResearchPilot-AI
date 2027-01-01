import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BookOpen, GitCompareArrows } from "lucide-react";
import { ApiError, isAbortError } from "../api/client";
import { listDocuments } from "../api/documents";
import { askQuestion } from "../api/qa";
import {
  EvidencePanel,
  type EvidenceTab,
  type InspectableTurn,
} from "../components/chat/EvidencePanel";
import {
  ComparisonMatrix,
  type ActiveEvidenceSelection,
} from "../components/comparison/ComparisonMatrix";
import { ComparisonSetupPanel } from "../components/comparison/ComparisonSetupPanel";
import { PageHeader } from "../components/layout/PageHeader";
import {
  API_LIMITS,
  type DocumentDetailResponse,
  type RetrievalMode,
} from "../types/api";
import {
  buildCellQuestion,
  buildSynthesisQuestion,
  COMPARISON_CONCURRENCY,
  createConcurrencyScheduler,
  DEFAULT_COMPARISON_TOP_K,
  DEFAULT_SELECTED_DIMENSION_IDS,
  formatComparisonApiError,
  hasSetupChangedFromRun,
  makeCellKey,
  MAX_COMPARISON_PAPERS,
  MIN_COMPARISON_PAPERS,
  resolveSelectedDimensions,
  runWithBoundedConcurrency,
  validateCustomDimension,
  type BuiltInDimensionId,
  type ComparisonCellState,
  type ComparisonRunSnapshot,
  type ConcurrencyScheduler,
  type DimensionSynthesisState,
} from "../utils/comparison";

const DESKTOP_BREAKPOINT_QUERY = "(min-width: 1280px)";

function getIsDesktopViewport(): boolean {
  if (
    typeof window === "undefined" ||
    typeof window.matchMedia !== "function"
  ) {
    return true;
  }
  return window.matchMedia(DESKTOP_BREAKPOINT_QUERY).matches;
}

export function ComparisonPage() {
  // Document catalog state
  const [documents, setDocuments] = useState<DocumentDetailResponse[]>([]);
  const [totalDocuments, setTotalDocuments] = useState(0);
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const docsControllerRef = useRef<AbortController | null>(null);
  const docsSeqRef = useRef(0);

  // Setup controls state
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [selectedDimensionIds, setSelectedDimensionIds] = useState<
    BuiltInDimensionId[]
  >(() => [...DEFAULT_SELECTED_DIMENSION_IDS]);
  const [customDimensionText, setCustomDimensionText] = useState<string>("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [rerank, setRerank] = useState<boolean>(false);
  const [topK, setTopK] = useState<number>(DEFAULT_COMPARISON_TOP_K);

  // Frozen comparison run state
  const [run, setRun] = useState<ComparisonRunSnapshot | null>(null);
  const [cells, setCells] = useState<Record<string, ComparisonCellState>>({});
  const [syntheses, setSyntheses] = useState<
    Record<string, DimensionSynthesisState>
  >({});
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [announcement, setAnnouncement] = useState<string>("");

  // Evidence panel state (collapsed by default on desktop and mobile)
  const [evidenceOpen, setEvidenceOpen] = useState<boolean>(false);
  const [activeEvidence, setActiveEvidence] =
    useState<ActiveEvidenceSelection | null>(null);
  const [evidenceTab, setEvidenceTab] = useState<EvidenceTab>("citations");
  const [highlightedLabel, setHighlightedLabel] = useState<string | null>(null);
  const [navigationNonce, setNavigationNonce] = useState<number>(0);
  const [isDesktop, setIsDesktop] = useState<boolean>(getIsDesktopViewport);

  const inspectedTurn: InspectableTurn | null = useMemo(() => {
    if (!run || !activeEvidence) return null;

    if (activeEvidence.kind === "cell") {
      const cell = cells[activeEvidence.key];
      if (!cell || cell.status !== "success") return null;

      let label = cell.question;
      for (const dimension of run.dimensions) {
        for (const paper of run.papers) {
          if (makeCellKey(paper.id, dimension.id) === activeEvidence.key) {
            label = `${paper.original_filename} — ${dimension.label}`;
            break;
          }
        }
      }

      return {
        id: `cell:${run.runId}:${activeEvidence.key}`,
        question: label,
        response: cell.response,
      };
    }

    const synthesis = syntheses[activeEvidence.key];
    if (!synthesis || synthesis.status !== "success") return null;
    const dimension = run.dimensions.find((d) => d.id === activeEvidence.key);
    return {
      id: `synthesis:${run.runId}:${activeEvidence.key}`,
      question: dimension
        ? `Cross-Paper Synthesis — ${dimension.label}`
        : synthesis.question,
      response: synthesis.response,
    };
  }, [run, activeEvidence, cells, syntheses]);

  const isEvidenceVisible = evidenceOpen && inspectedTurn !== null;
  const isMobileDrawerOpen = !isDesktop && isEvidenceVisible;
  const isDesktopEvidenceOpen = isDesktop && isEvidenceVisible;

  const hasActiveCellWork = useMemo(
    () =>
      Object.values(cells).some(
        (cell) => cell.status === "queued" || cell.status === "loading",
      ),
    [cells],
  );
  const canCancelRun = isRunning || hasActiveCellWork;

  // Concurrency, cancellation & focus management refs
  const isMountedRef = useRef(true);
  const runRef = useRef<ComparisonRunSnapshot | null>(null);
  const activeRunIdRef = useRef(0);
  const batchTokenRef = useRef(0);
  const schedulerRef = useRef<ConcurrencyScheduler>(
    createConcurrencyScheduler(COMPARISON_CONCURRENCY),
  );
  const runControllerRef = useRef<AbortController | null>(null);
  const cellRetryControllersRef = useRef<Map<string, AbortController>>(
    new Map(),
  );
  const cellRetrySeqRef = useRef<Map<string, number>>(new Map());
  const synthesisControllersRef = useRef<Map<string, AbortController>>(
    new Map(),
  );
  const synthesisSeqRef = useRef<Map<string, number>>(new Map());

  const isEvidenceVisibleRef = useRef(isEvidenceVisible);
  isEvidenceVisibleRef.current = isEvidenceVisible;
  const wasDesktopRef = useRef(isDesktop);
  const drawerCloseButtonRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasMobileDrawerOpenRef = useRef(false);
  const focusCloseOnDrawerOpenRef = useRef(true);

  const captureTriggerFocusIfClosed = useCallback(() => {
    if (!isEvidenceVisibleRef.current) {
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;
    }
  }, []);

  const abortAllActiveRequests = useCallback(() => {
    runControllerRef.current?.abort();
    runControllerRef.current = null;
    for (const [cellKey, controller] of cellRetryControllersRef.current.entries()) {
      cellRetrySeqRef.current.set(
        cellKey,
        (cellRetrySeqRef.current.get(cellKey) ?? 0) + 1,
      );
      controller.abort();
    }
    cellRetryControllersRef.current.clear();
    for (const [dimensionId, controller] of synthesisControllersRef.current.entries()) {
      synthesisSeqRef.current.set(
        dimensionId,
        (synthesisSeqRef.current.get(dimensionId) ?? 0) + 1,
      );
      controller.abort();
    }
    synthesisControllersRef.current.clear();
  }, []);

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
      setSelectedPaperIds((prev) =>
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
      activeRunIdRef.current += 1;
      batchTokenRef.current += 1;
      abortAllActiveRequests();
    };
  }, [loadDocuments, abortAllActiveRequests]);

  // Responsive breakpoint listener for mobile modal drawer vs desktop side pane
  useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const mediaQuery = window.matchMedia(DESKTOP_BREAKPOINT_QUERY);
    setIsDesktop(mediaQuery.matches);
    wasDesktopRef.current = mediaQuery.matches;

    const handleViewportChange = (event: MediaQueryListEvent) => {
      const previouslyDesktop = wasDesktopRef.current;
      wasDesktopRef.current = event.matches;
      setIsDesktop(event.matches);
      if (!previouslyDesktop && event.matches) {
        // Close mobile modal drawer cleanly when resizing up to desktop
        setEvidenceOpen(false);
      }
    };

    mediaQuery.addEventListener("change", handleViewportChange);
    return () => {
      mediaQuery.removeEventListener("change", handleViewportChange);
    };
  }, []);

  // Keep evidenceOpen aligned when the inspected result is invalidated (e.g. retry or re-synthesis)
  useEffect(() => {
    if (evidenceOpen && inspectedTurn === null) {
      setEvidenceOpen(false);
    }
  }, [evidenceOpen, inspectedTurn]);

  // Accessible focus management for the mobile modal evidence drawer
  useEffect(() => {
    if (isMobileDrawerOpen && !wasMobileDrawerOpenRef.current) {
      if (focusCloseOnDrawerOpenRef.current) {
        drawerCloseButtonRef.current?.focus();
      }
    } else if (!isMobileDrawerOpen && wasMobileDrawerOpenRef.current) {
      if (previousFocusRef.current?.isConnected) {
        previousFocusRef.current.focus();
      }
      previousFocusRef.current = null;
    } else if (!isEvidenceVisible) {
      previousFocusRef.current = null;
    }
    wasMobileDrawerOpenRef.current = isMobileDrawerOpen;
  }, [isMobileDrawerOpen, isEvidenceVisible]);

  // Escape key closes mobile modal drawer
  useEffect(() => {
    if (!isMobileDrawerOpen) return;
    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setEvidenceOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isMobileDrawerOpen]);

  const handleRerankChange = (enabled: boolean) => {
    setRerank(enabled);
    if (enabled && topK > API_LIMITS.rerankerCandidateLimit) {
      setTopK(API_LIMITS.rerankerCandidateLimit);
    }
  };

  const effectiveTopK = rerank
    ? Math.min(topK, API_LIMITS.rerankerCandidateLimit)
    : Math.min(topK, API_LIMITS.maxRetrievalTopK);

  const hasSetupChanged = useMemo(
    () =>
      hasSetupChangedFromRun(
        run,
        selectedPaperIds,
        selectedDimensionIds,
        customDimensionText,
        { mode, rerank, topK: effectiveTopK },
      ),
    [
      run,
      selectedPaperIds,
      selectedDimensionIds,
      customDimensionText,
      mode,
      rerank,
      effectiveTopK,
    ],
  );

  const handleGenerate = useCallback(async () => {
    if (
      selectedPaperIds.length < MIN_COMPARISON_PAPERS ||
      selectedPaperIds.length > MAX_COMPARISON_PAPERS
    ) {
      return;
    }
    if (validateCustomDimension(customDimensionText) !== null) {
      return;
    }

    const docById = new Map(documents.map((doc) => [doc.id, doc]));
    const selectedPapers: DocumentDetailResponse[] = [];
    for (const id of selectedPaperIds) {
      const doc = docById.get(id);
      if (doc && doc.status === "completed" && doc.is_indexed) {
        selectedPapers.push(doc);
      }
    }
    if (selectedPapers.length < MIN_COMPARISON_PAPERS) {
      return;
    }

    const dimensions = resolveSelectedDimensions(
      selectedDimensionIds,
      customDimensionText,
    );
    if (dimensions.length === 0) {
      return;
    }

    abortAllActiveRequests();
    const runId = ++activeRunIdRef.current;
    const batchToken = ++batchTokenRef.current;
    const controller = new AbortController();
    runControllerRef.current = controller;

    const snapshot: ComparisonRunSnapshot = {
      runId,
      papers: selectedPapers,
      dimensions,
      config: {
        mode,
        rerank,
        topK: effectiveTopK,
      },
      startedAt: new Date().toISOString(),
    };

    const initialCells: Record<string, ComparisonCellState> = {};
    for (const dimension of dimensions) {
      for (const paper of selectedPapers) {
        initialCells[makeCellKey(paper.id, dimension.id)] = {
          status: "queued",
        };
      }
    }

    runRef.current = snapshot;
    setRun(snapshot);
    setCells(initialCells);
    setSyntheses({});
    setActiveEvidence(null);
    setHighlightedLabel(null);
    setEvidenceOpen(false);
    setIsRunning(true);
    setAnnouncement(
      `Starting comparison of ${selectedPapers.length} papers across ${dimensions.length} dimensions.`,
    );

    const tasks: Array<(signal: AbortSignal) => Promise<void>> = [];
    for (const dimension of dimensions) {
      const question = buildCellQuestion(dimension);
      for (const paper of selectedPapers) {
        const cellKey = makeCellKey(paper.id, dimension.id);
        tasks.push(async (signal) => {
          if (
            !isMountedRef.current ||
            signal.aborted ||
            activeRunIdRef.current !== runId ||
            batchTokenRef.current !== batchToken
          ) {
            return;
          }

          setCells((prev) => ({
            ...prev,
            [cellKey]: { status: "loading" },
          }));

          try {
            const response = await askQuestion(
              {
                question,
                document_ids: [paper.id],
                mode: snapshot.config.mode,
                top_k: snapshot.config.topK,
                rerank: snapshot.config.rerank,
                include_retrieved_chunks: true,
              },
              signal,
            );

            if (
              !isMountedRef.current ||
              signal.aborted ||
              activeRunIdRef.current !== runId ||
              batchTokenRef.current !== batchToken
            ) {
              return;
            }

            setCells((prev) => ({
              ...prev,
              [cellKey]: {
                status: "success",
                response,
                question,
              },
            }));
          } catch (error) {
            if (
              !isMountedRef.current ||
              isAbortError(error) ||
              signal.aborted ||
              activeRunIdRef.current !== runId ||
              batchTokenRef.current !== batchToken
            ) {
              return;
            }

            const formatted = formatComparisonApiError(error);
            setCells((prev) => ({
              ...prev,
              [cellKey]: {
                status: "error",
                errorMessage: formatted.message,
                errorCode: formatted.errorCode,
                httpStatus: formatted.httpStatus,
                question,
              },
            }));
          }
        });
      }
    }

    try {
      await runWithBoundedConcurrency(
        tasks,
        COMPARISON_CONCURRENCY,
        controller.signal,
        schedulerRef.current,
      );
    } finally {
      if (
        isMountedRef.current &&
        activeRunIdRef.current === runId &&
        batchTokenRef.current === batchToken
      ) {
        runControllerRef.current = null;
        setIsRunning(false);
        setAnnouncement("Comparison matrix generation complete.");
      }
    }
  }, [
    selectedPaperIds,
    selectedDimensionIds,
    customDimensionText,
    documents,
    mode,
    rerank,
    effectiveTopK,
    abortAllActiveRequests,
  ]);

  const handleCancelRun = useCallback(() => {
    const snapshot = runRef.current;
    runControllerRef.current?.abort();
    runControllerRef.current = null;
    batchTokenRef.current += 1;

    // Defensively invalidate and abort all active or queued per-cell retries
    for (const [cellKey, controller] of cellRetryControllersRef.current.entries()) {
      cellRetrySeqRef.current.set(
        cellKey,
        (cellRetrySeqRef.current.get(cellKey) ?? 0) + 1,
      );
      controller.abort();
    }
    cellRetryControllersRef.current.clear();

    setIsRunning(false);

    if (snapshot) {
      const dimensionMap = new Map(
        snapshot.dimensions.map((dim) => [dim.id, dim]),
      );
      for (const dimension of snapshot.dimensions) {
        for (const paper of snapshot.papers) {
          const key = makeCellKey(paper.id, dimension.id);
          cellRetrySeqRef.current.set(
            key,
            (cellRetrySeqRef.current.get(key) ?? 0) + 1,
          );
        }
      }

      setCells((prev) => {
        let changed = false;
        const next: Record<string, ComparisonCellState> = { ...prev };
        for (const dimension of snapshot.dimensions) {
          const dim = dimensionMap.get(dimension.id);
          const question = dim ? buildCellQuestion(dim) : dimension.cellPrompt;
          for (const paper of snapshot.papers) {
            const key = makeCellKey(paper.id, dimension.id);
            const current = next[key];
            if (
              !current ||
              current.status === "queued" ||
              current.status === "loading"
            ) {
              next[key] = { status: "cancelled", question };
              changed = true;
            }
          }
        }
        return changed ? next : prev;
      });
    }
    setAnnouncement("Comparison run cancelled. Completed cells were preserved.");
  }, []);

  const handleClearComparison = useCallback(() => {
    abortAllActiveRequests();
    activeRunIdRef.current += 1;
    batchTokenRef.current += 1;
    runRef.current = null;
    setRun(null);
    setCells({});
    setSyntheses({});
    setIsRunning(false);
    setActiveEvidence(null);
    setHighlightedLabel(null);
    setEvidenceOpen(false);
    setAnnouncement("Comparison cleared.");
  }, [abortAllActiveRequests]);

  const handleRetryCell = useCallback(
    async (paperId: string, dimensionId: string) => {
      const snapshot = runRef.current;
      if (!snapshot) return;

      const paper = snapshot.papers.find((item) => item.id === paperId);
      const dimension = snapshot.dimensions.find(
        (item) => item.id === dimensionId,
      );
      if (!paper || !dimension) return;

      const cellKey = makeCellKey(paper.id, dimension.id);
      const runId = snapshot.runId;
      const question = buildCellQuestion(dimension);

      cellRetryControllersRef.current.get(cellKey)?.abort();
      const controller = new AbortController();
      cellRetryControllersRef.current.set(cellKey, controller);
      const retrySeq = (cellRetrySeqRef.current.get(cellKey) ?? 0) + 1;
      cellRetrySeqRef.current.set(cellKey, retrySeq);

      setCells((prev) => ({
        ...prev,
        [cellKey]: { status: "queued" },
      }));

      try {
        const response = await schedulerRef.current.schedule(
          async (signal) => {
            if (
              !isMountedRef.current ||
              signal.aborted ||
              activeRunIdRef.current !== runId ||
              cellRetrySeqRef.current.get(cellKey) !== retrySeq
            ) {
              const abortErr = new Error("The operation was aborted.");
              abortErr.name = "AbortError";
              throw abortErr;
            }

            setCells((prev) => ({
              ...prev,
              [cellKey]: { status: "loading" },
            }));

            return askQuestion(
              {
                question,
                document_ids: [paper.id],
                mode: snapshot.config.mode,
                top_k: snapshot.config.topK,
                rerank: snapshot.config.rerank,
                include_retrieved_chunks: true,
              },
              signal,
            );
          },
          controller.signal,
        );

        if (
          !isMountedRef.current ||
          controller.signal.aborted ||
          activeRunIdRef.current !== runId ||
          cellRetrySeqRef.current.get(cellKey) !== retrySeq
        ) {
          return;
        }

        setCells((prev) => ({
          ...prev,
          [cellKey]: {
            status: "success",
            response,
            question,
          },
        }));
      } catch (error) {
        if (
          !isMountedRef.current ||
          isAbortError(error) ||
          controller.signal.aborted ||
          activeRunIdRef.current !== runId ||
          cellRetrySeqRef.current.get(cellKey) !== retrySeq
        ) {
          return;
        }

        const formatted = formatComparisonApiError(error);
        setCells((prev) => ({
          ...prev,
          [cellKey]: {
            status: "error",
            errorMessage: formatted.message,
            errorCode: formatted.errorCode,
            httpStatus: formatted.httpStatus,
            question,
          },
        }));
      } finally {
        if (cellRetryControllersRef.current.get(cellKey) === controller) {
          cellRetryControllersRef.current.delete(cellKey);
        }
      }
    },
    [],
  );

  const handleSynthesizeDimension = useCallback(async (dimensionId: string) => {
    const snapshot = runRef.current;
    if (!snapshot) return;

    const dimension = snapshot.dimensions.find(
      (item) => item.id === dimensionId,
    );
    if (!dimension) return;

    const runId = snapshot.runId;
    const question = buildSynthesisQuestion(dimension, snapshot.papers);

    synthesisControllersRef.current.get(dimensionId)?.abort();
    const controller = new AbortController();
    synthesisControllersRef.current.set(dimensionId, controller);
    const synthSeq = (synthesisSeqRef.current.get(dimensionId) ?? 0) + 1;
    synthesisSeqRef.current.set(dimensionId, synthSeq);

    setSyntheses((prev) => ({
      ...prev,
      [dimensionId]: { status: "queued", question },
    }));

    try {
      const response = await schedulerRef.current.schedule(
        async (signal) => {
          if (
            !isMountedRef.current ||
            signal.aborted ||
            activeRunIdRef.current !== runId ||
            synthesisSeqRef.current.get(dimensionId) !== synthSeq
          ) {
            const abortErr = new Error("The operation was aborted.");
            abortErr.name = "AbortError";
            throw abortErr;
          }

          setSyntheses((prev) => ({
            ...prev,
            [dimensionId]: { status: "loading", question },
          }));

          return askQuestion(
            {
              question,
              document_ids: snapshot.papers.map((paper) => paper.id),
              mode: snapshot.config.mode,
              top_k: snapshot.config.topK,
              rerank: snapshot.config.rerank,
              include_retrieved_chunks: true,
            },
            signal,
          );
        },
        controller.signal,
      );

      if (
        !isMountedRef.current ||
        controller.signal.aborted ||
        activeRunIdRef.current !== runId ||
        synthesisSeqRef.current.get(dimensionId) !== synthSeq
      ) {
        return;
      }

      setSyntheses((prev) => ({
        ...prev,
        [dimensionId]: {
          status: "success",
          response,
          question,
        },
      }));
    } catch (error) {
      if (
        !isMountedRef.current ||
        isAbortError(error) ||
        controller.signal.aborted ||
        activeRunIdRef.current !== runId ||
        synthesisSeqRef.current.get(dimensionId) !== synthSeq
      ) {
        return;
      }

      const formatted = formatComparisonApiError(error);
      setSyntheses((prev) => ({
        ...prev,
        [dimensionId]: {
          status: "error",
          errorMessage: formatted.message,
          errorCode: formatted.errorCode,
          httpStatus: formatted.httpStatus,
          question,
        },
      }));
    } finally {
      if (synthesisControllersRef.current.get(dimensionId) === controller) {
        synthesisControllersRef.current.delete(dimensionId);
      }
    }
  }, []);

  const handleCancelSynthesis = useCallback((dimensionId: string) => {
    const snapshot = runRef.current;
    synthesisControllersRef.current.get(dimensionId)?.abort();
    synthesisControllersRef.current.delete(dimensionId);
    const nextSeq = (synthesisSeqRef.current.get(dimensionId) ?? 0) + 1;
    synthesisSeqRef.current.set(dimensionId, nextSeq);

    const dimension = snapshot?.dimensions.find(
      (item) => item.id === dimensionId,
    );
    const question =
      dimension && snapshot
        ? buildSynthesisQuestion(dimension, snapshot.papers)
        : "";

    setSyntheses((prev) => ({
      ...prev,
      [dimensionId]: { status: "cancelled", question },
    }));
  }, []);

  // Evidence Panel handlers
  const handleSelectCellCitation = useCallback(
    (cellKey: string, sourceLabel: string) => {
      captureTriggerFocusIfClosed();
      focusCloseOnDrawerOpenRef.current = false;
      setActiveEvidence({ kind: "cell", key: cellKey });
      setEvidenceTab("citations");
      setHighlightedLabel(sourceLabel);
      setNavigationNonce((n) => n + 1);
      setEvidenceOpen(true);
    },
    [captureTriggerFocusIfClosed],
  );

  const handleInspectCell = useCallback(
    (cellKey: string) => {
      const cell = cells[cellKey];
      if (!cell || cell.status !== "success") return;

      captureTriggerFocusIfClosed();
      focusCloseOnDrawerOpenRef.current = true;
      setActiveEvidence({ kind: "cell", key: cellKey });
      setHighlightedLabel(cell.response.citations[0]?.source_label ?? null);
      setEvidenceTab(
        cell.response.citations.length > 0
          ? "citations"
          : cell.response.retrieved_chunks &&
              cell.response.retrieved_chunks.length > 0
            ? "retrieved"
            : "citations",
      );
      setEvidenceOpen(true);
    },
    [cells, captureTriggerFocusIfClosed],
  );

  const handleSelectSynthesisCitation = useCallback(
    (dimensionId: string, sourceLabel: string) => {
      captureTriggerFocusIfClosed();
      focusCloseOnDrawerOpenRef.current = false;
      setActiveEvidence({ kind: "synthesis", key: dimensionId });
      setEvidenceTab("citations");
      setHighlightedLabel(sourceLabel);
      setNavigationNonce((n) => n + 1);
      setEvidenceOpen(true);
    },
    [captureTriggerFocusIfClosed],
  );

  const handleInspectSynthesis = useCallback(
    (dimensionId: string) => {
      const synthesis = syntheses[dimensionId];
      if (!synthesis || synthesis.status !== "success") return;

      captureTriggerFocusIfClosed();
      focusCloseOnDrawerOpenRef.current = true;
      setActiveEvidence({ kind: "synthesis", key: dimensionId });
      setHighlightedLabel(
        synthesis.response.citations[0]?.source_label ?? null,
      );
      setEvidenceTab(
        synthesis.response.citations.length > 0
          ? "citations"
          : synthesis.response.retrieved_chunks &&
              synthesis.response.retrieved_chunks.length > 0
            ? "retrieved"
            : "citations",
      );
      setEvidenceOpen(true);
    },
    [syntheses, captureTriggerFocusIfClosed],
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Paper Comparison"
        description="Compare 2–4 indexed research papers side by side across structured scientific dimensions with page-level verified citations."
        actions={
          inspectedTurn && !isEvidenceVisible ? (
            <button
              type="button"
              onClick={() => {
                captureTriggerFocusIfClosed();
                focusCloseOnDrawerOpenRef.current = true;
                setEvidenceOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
            >
              <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
              <span>
                Open Evidence ({inspectedTurn.response.citations.length})
              </span>
            </button>
          ) : null
        }
      />

      {/* Screen-reader status announcements */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>

      {/* Main Content + Collapsible Single-Instance Evidence Panel */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div
          aria-hidden={isMobileDrawerOpen ? true : undefined}
          className={`space-y-6 ${
            isDesktopEvidenceOpen ? "xl:col-span-8" : "xl:col-span-12"
          }`}
        >
          <ComparisonSetupPanel
            documents={documents}
            totalDocuments={totalDocuments}
            isLoadingDocuments={isLoadingDocuments}
            documentsError={documentsError}
            onRefreshDocuments={() => void loadDocuments()}
            selectedPaperIds={selectedPaperIds}
            onChangeSelectedPaperIds={setSelectedPaperIds}
            selectedDimensionIds={selectedDimensionIds}
            onChangeSelectedDimensionIds={setSelectedDimensionIds}
            customDimensionText={customDimensionText}
            onChangeCustomDimensionText={setCustomDimensionText}
            mode={mode}
            onChangeMode={setMode}
            rerank={rerank}
            onChangeRerank={handleRerankChange}
            topK={topK}
            onChangeTopK={setTopK}
            isRunning={isRunning}
            canCancel={canCancelRun}
            hasComparisonRun={run !== null}
            hasSetupChanged={hasSetupChanged}
            onGenerate={() => void handleGenerate()}
            onCancel={handleCancelRun}
            onClear={handleClearComparison}
          />

          {run ? (
            <ComparisonMatrix
              run={run}
              cells={cells}
              syntheses={syntheses}
              isRunning={isRunning}
              canCancel={canCancelRun}
              isDesktopEvidenceOpen={isDesktopEvidenceOpen}
              activeEvidence={activeEvidence}
              highlightedLabel={highlightedLabel}
              onCancelRun={handleCancelRun}
              onRetryCell={(paperId, dimensionId) =>
                void handleRetryCell(paperId, dimensionId)
              }
              onSelectCellCitation={handleSelectCellCitation}
              onInspectCell={handleInspectCell}
              onSynthesizeDimension={(dimensionId) =>
                void handleSynthesizeDimension(dimensionId)
              }
              onCancelSynthesis={handleCancelSynthesis}
              onSelectSynthesisCitation={handleSelectSynthesisCitation}
              onInspectSynthesis={handleInspectSynthesis}
            />
          ) : (
            <section
              aria-label="Comparison workspace placeholder"
              className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white px-6 py-14 text-center"
            >
              <div className="flex h-12 w-12 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-indigo-600">
                <GitCompareArrows className="h-5 w-5" aria-hidden="true" />
              </div>
              <h2 className="mt-3 text-sm font-semibold text-slate-900">
                Ready to compare research papers
              </h2>
              <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
                Select 2–4 indexed papers and your desired scientific dimensions
                above, then click Generate Comparison to retrieve grounded,
                citation-backed evidence for each paper.
              </p>
            </section>
          )}
        </div>

        {/* Single-Instance Collapsible Evidence Panel (closed by default on desktop; modal drawer < 1280px) */}
        {isEvidenceVisible ? (
          <div
            role={isMobileDrawerOpen ? "dialog" : undefined}
            aria-modal={isMobileDrawerOpen ? true : undefined}
            aria-label={
              isMobileDrawerOpen ? "Source evidence drawer" : undefined
            }
            className={
              isMobileDrawerOpen
                ? "fixed inset-0 z-40 flex justify-end"
                : "xl:sticky xl:top-20 xl:col-span-4 xl:h-[calc(100vh-8rem)]"
            }
          >
            {isMobileDrawerOpen ? (
              <div
                data-testid="mobile-evidence-backdrop"
                className="fixed inset-0 bg-slate-900/40"
                onClick={() => setEvidenceOpen(false)}
                aria-hidden="true"
              />
            ) : null}
            <div
              className={
                isMobileDrawerOpen
                  ? "relative z-50 h-full w-full max-w-lg p-3"
                  : "h-full w-full"
              }
            >
              <EvidencePanel
                turn={inspectedTurn}
                activeTab={evidenceTab}
                onChangeTab={setEvidenceTab}
                highlightedLabel={highlightedLabel}
                navigationNonce={navigationNonce}
                onSelectCitationLabel={(label) => setHighlightedLabel(label)}
                onCloseMobile={() => setEvidenceOpen(false)}
                closeButtonRef={drawerCloseButtonRef}
              />
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
