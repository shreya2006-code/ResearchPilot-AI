import { ApiError } from "../api/client";
import {
  API_LIMITS,
  type AnswerCitationResponse,
  type DocumentDetailResponse,
  type QAResponse,
  type RetrievalMode,
} from "../types/api";

export const MIN_COMPARISON_PAPERS = 2;
export const MAX_COMPARISON_PAPERS = 4;
export const COMPARISON_CONCURRENCY = 2;
export const DEFAULT_COMPARISON_TOP_K = 6;
export const MAX_CUSTOM_DIMENSION_LENGTH = 300;
export const CUSTOM_DIMENSION_ID = "custom" as const;

export type BuiltInDimensionId =
  | "objective"
  | "methodology"
  | "model"
  | "datasets"
  | "metrics"
  | "limitations"
  | "gaps";

export type ComparisonDimensionId =
  | BuiltInDimensionId
  | typeof CUSTOM_DIMENSION_ID;

export interface ComparisonDimensionDefinition {
  id: BuiltInDimensionId;
  label: string;
  description: string;
  defaultSelected: boolean;
  cellPrompt: string;
  synthesisPromptPrefix: string;
}

export interface ResolvedComparisonDimension {
  id: ComparisonDimensionId;
  label: string;
  description: string;
  isCustom: boolean;
  cellPrompt: string;
  synthesisPromptPrefix: string;
}

export interface ComparisonRunConfig {
  mode: RetrievalMode;
  rerank: boolean;
  topK: number;
}

export type ComparisonCellState =
  | { status: "queued" }
  | { status: "loading" }
  | { status: "success"; response: QAResponse; question: string }
  | {
      status: "error";
      errorMessage: string;
      errorCode: string;
      httpStatus: number;
      question: string;
    }
  | { status: "cancelled"; question: string };

export type DimensionSynthesisState =
  | { status: "idle" }
  | { status: "queued"; question: string }
  | { status: "loading"; question: string }
  | { status: "success"; response: QAResponse; question: string }
  | {
      status: "error";
      errorMessage: string;
      errorCode: string;
      httpStatus: number;
      question: string;
    }
  | { status: "cancelled"; question: string };

export interface SynthesisCitedPaper {
  documentId: string;
  filename: string;
}

export interface ComparisonRunSnapshot {
  runId: number;
  papers: DocumentDetailResponse[];
  dimensions: ResolvedComparisonDimension[];
  config: ComparisonRunConfig;
  startedAt: string;
}

export const COMPARISON_DIMENSIONS: readonly ComparisonDimensionDefinition[] = [
  {
    id: "objective",
    label: "Research Objective",
    description: "Core problem statement, research question, and primary goal.",
    defaultSelected: true,
    cellPrompt:
      "What is the primary research objective, core problem statement, and main goal addressed in this paper? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the primary research objectives and problem formulations across the selected papers.",
  },
  {
    id: "methodology",
    label: "Proposed Methodology",
    description: "Core approach, pipeline, or methodological contributions.",
    defaultSelected: true,
    cellPrompt:
      "What is the proposed methodology, core approach, and key methodological contribution described in this paper? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the proposed methodologies and technical approaches across the selected papers.",
  },
  {
    id: "model",
    label: "Model / Algorithm",
    description: "Architecture, algorithm formulation, or theoretical mechanism.",
    defaultSelected: false,
    cellPrompt:
      "What specific model architecture, algorithm, or mathematical formulation does this paper introduce or use? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the model architectures, algorithms, or formulations used across the selected papers.",
  },
  {
    id: "datasets",
    label: "Datasets & Experimental Setup",
    description: "Benchmarks, corpora, baselines, and evaluation protocols.",
    defaultSelected: false,
    cellPrompt:
      "What datasets, benchmarks, baselines, and experimental setup are used to evaluate the approach in this paper? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the datasets, benchmarks, baselines, and experimental setups across the selected papers.",
  },
  {
    id: "metrics",
    label: "Evaluation Metrics & Results",
    description: "Reported quantitative metrics, benchmark scores, and key findings.",
    defaultSelected: true,
    cellPrompt:
      "What evaluation metrics and quantitative or qualitative results are reported in this paper, including key comparisons against baselines? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the evaluation metrics and reported empirical results across the selected papers.",
  },
  {
    id: "limitations",
    label: "Reported Limitations",
    description: "Explicit constraints, failure cases, or threats to validity.",
    defaultSelected: false,
    cellPrompt:
      "What limitations, constraints, failure modes, or threats to validity are explicitly reported in this paper? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the limitations, constraints, and caveats reported across the selected papers.",
  },
  {
    id: "gaps",
    label: "Research Gaps & Future Directions",
    description: "Open problems and future work suggested by the authors.",
    defaultSelected: false,
    cellPrompt:
      "What open research gaps, unresolved challenges, or future research directions are identified in this paper? Answer concisely using only evidence from the paper.",
    synthesisPromptPrefix:
      "Compare and contrast the open research gaps and future work directions identified across the selected papers.",
  },
];

export const DEFAULT_SELECTED_DIMENSION_IDS: readonly BuiltInDimensionId[] =
  COMPARISON_DIMENSIONS.filter((dim) => dim.defaultSelected).map(
    (dim) => dim.id,
  );

export function makeCellKey(paperId: string, dimensionId: string): string {
  return `${paperId}::${dimensionId}`;
}

export function normalizeCustomDimension(raw: string): string {
  return raw.replace(/\s+/g, " ").trim();
}

export function validateCustomDimension(raw: string): string | null {
  const normalized = normalizeCustomDimension(raw);
  if (normalized.length > MAX_CUSTOM_DIMENSION_LENGTH) {
    return `Custom dimension must not exceed ${MAX_CUSTOM_DIMENSION_LENGTH} characters.`;
  }
  return null;
}

export function resolveSelectedDimensions(
  selectedIds: readonly BuiltInDimensionId[],
  customDimensionText: string,
): ResolvedComparisonDimension[] {
  const selectedSet = new Set<BuiltInDimensionId>(selectedIds);
  const resolved: ResolvedComparisonDimension[] = [];

  for (const dim of COMPARISON_DIMENSIONS) {
    if (selectedSet.has(dim.id)) {
      resolved.push({
        id: dim.id,
        label: dim.label,
        description: dim.description,
        isCustom: false,
        cellPrompt: dim.cellPrompt,
        synthesisPromptPrefix: dim.synthesisPromptPrefix,
      });
    }
  }

  const normalizedCustom = normalizeCustomDimension(customDimensionText);
  if (normalizedCustom.length > 0) {
    if (normalizedCustom.length > MAX_CUSTOM_DIMENSION_LENGTH) {
      throw new Error(
        `Custom dimension must not exceed ${MAX_CUSTOM_DIMENSION_LENGTH} characters.`,
      );
    }
    resolved.push({
      id: CUSTOM_DIMENSION_ID,
      label: normalizedCustom,
      description: "Custom researcher-defined comparison dimension.",
      isCustom: true,
      cellPrompt: `Regarding the aspect "${normalizedCustom}", what does this paper report? Answer concisely using only evidence from the paper.`,
      synthesisPromptPrefix: `Compare and contrast the selected papers regarding the aspect "${normalizedCustom}".`,
    });
  }

  return resolved;
}

export function buildCellQuestion(
  dimension: ResolvedComparisonDimension,
): string {
  const question = dimension.cellPrompt.trim();
  if (!question) {
    throw new Error("Comparison question must not be empty.");
  }
  if (question.length > API_LIMITS.maxQuestionLength) {
    throw new Error(
      `Comparison question exceeds maximum length of ${API_LIMITS.maxQuestionLength} characters.`,
    );
  }
  return question;
}

export function buildSynthesisQuestion(
  dimension: ResolvedComparisonDimension,
  papers: readonly Pick<DocumentDetailResponse, "original_filename">[],
): string {
  const prefix = dimension.synthesisPromptPrefix.trim();
  const guidance =
    "Summarize key agreements, methodological or empirical differences, and any gaps or contradictions strictly from the retrieved passages. Cite every claim with inline source labels and explicitly note if evidence is missing for any paper.";

  if (papers.length === 0) {
    const fallback = `${prefix} ${guidance}`.trim();
    if (fallback.length > API_LIMITS.maxQuestionLength) {
      throw new Error(
        `Synthesis question exceeds maximum length of ${API_LIMITS.maxQuestionLength} characters.`,
      );
    }
    return fallback;
  }

  const paperNames = papers
    .map((paper) => paper.original_filename.trim())
    .filter((name) => name.length > 0);
  const baseWithPapers =
    paperNames.length > 0
      ? `${prefix} Papers in scope: ${paperNames.join("; ")}. ${guidance}`
      : `${prefix} ${guidance}`;

  if (baseWithPapers.length <= API_LIMITS.maxQuestionLength) {
    return baseWithPapers;
  }

  // Gracefully omit verbose filenames if combined length would exceed API limit
  const compact = `${prefix} ${guidance}`.trim();
  if (compact.length > API_LIMITS.maxQuestionLength) {
    throw new Error(
      `Synthesis question exceeds maximum length of ${API_LIMITS.maxQuestionLength} characters.`,
    );
  }
  return compact;
}

export function hasSetupChangedFromRun(
  run: ComparisonRunSnapshot | null,
  selectedPaperIds: readonly string[],
  selectedDimensionIds: readonly BuiltInDimensionId[],
  customDimensionText: string,
  config: ComparisonRunConfig,
): boolean {
  if (!run) {
    return false;
  }

  if (run.papers.length !== selectedPaperIds.length) {
    return true;
  }
  for (let i = 0; i < run.papers.length; i += 1) {
    if (run.papers[i]?.id !== selectedPaperIds[i]) {
      return true;
    }
  }

  if (
    run.config.mode !== config.mode ||
    run.config.rerank !== config.rerank ||
    run.config.topK !== config.topK
  ) {
    return true;
  }

  if (validateCustomDimension(customDimensionText) !== null) {
    return true;
  }

  const currentDimensions = resolveSelectedDimensions(
    selectedDimensionIds,
    customDimensionText,
  );
  if (run.dimensions.length !== currentDimensions.length) {
    return true;
  }
  for (let i = 0; i < run.dimensions.length; i += 1) {
    const runDim = run.dimensions[i];
    const currentDim = currentDimensions[i];
    if (
      !runDim ||
      !currentDim ||
      runDim.id !== currentDim.id ||
      runDim.label !== currentDim.label
    ) {
      return true;
    }
  }

  return false;
}

export function formatComparisonApiError(error: unknown): {
  message: string;
  errorCode: string;
  httpStatus: number;
} {
  if (error instanceof ApiError) {
    if (error.status === 429) {
      return {
        message: error.detail
          ? `${error.detail} Wait briefly and retry this cell.`
          : "Rate limit reached. Wait briefly and retry this cell.",
        errorCode: error.errorCode,
        httpStatus: error.status,
      };
    }
    if (error.status === 503) {
      return {
        message:
          error.detail ||
          "The QA service is temporarily unavailable. Retry this cell in a moment.",
        errorCode: error.errorCode,
        httpStatus: error.status,
      };
    }
    if (error.status === 504) {
      return {
        message:
          error.detail ||
          "The request timed out while generating the grounded comparison cell. Retry this cell.",
        errorCode: error.errorCode,
        httpStatus: error.status,
      };
    }
    return {
      message: error.detail || "Unable to complete comparison query.",
      errorCode: error.errorCode,
      httpStatus: error.status,
    };
  }

  return {
    message: "An unexpected error occurred while running this comparison query.",
    errorCode: "request_failed",
    httpStatus: 0,
  };
}

export function getCitedPapersForRun(
  citations: readonly AnswerCitationResponse[],
  runPapers: readonly Pick<
    DocumentDetailResponse,
    "id" | "original_filename"
  >[],
): SynthesisCitedPaper[] {
  const runPaperMap = new Map<string, string>(
    runPapers.map((paper) => [paper.id, paper.original_filename]),
  );
  const seenIds = new Set<string>();
  const cited: SynthesisCitedPaper[] = [];

  for (const citation of citations) {
    const docId = citation.document_id;
    if (!runPaperMap.has(docId) || seenIds.has(docId)) {
      continue;
    }
    seenIds.add(docId);
    cited.push({
      documentId: docId,
      filename: runPaperMap.get(docId) ?? citation.original_filename,
    });
  }

  return cited;
}

export interface ConcurrencyScheduler {
  readonly limit: number;
  schedule: <T>(
    task: (signal: AbortSignal) => Promise<T>,
    signal: AbortSignal,
  ) => Promise<T>;
  getActiveCount: () => number;
  getQueuedCount: () => number;
}

function createAbortError(): Error {
  const error = new Error("The operation was aborted.");
  error.name = "AbortError";
  return error;
}

/**
 * Shared abort-aware FIFO concurrency scheduler.
 *
 * Guarantees at most `limit` simultaneous in-flight tasks across all callers
 * (batch cells, per-cell retries, and cross-paper syntheses). Queued tasks are
 * removed immediately on abort without ever invoking `task`. Once a task has
 * started, its slot is released only when the underlying task promise actually
 * resolves or rejects (e.g., `fetch` rejecting with `AbortError`), preventing
 * more than `limit` unsettled operations from running concurrently.
 */
export function createConcurrencyScheduler(
  limit: number = COMPARISON_CONCURRENCY,
): ConcurrencyScheduler {
  if (!Number.isInteger(limit) || limit < 1) {
    throw new Error("Concurrency limit must be a positive integer.");
  }

  interface QueueEntry {
    run: () => void;
    abortFromQueue: () => void;
  }

  let activeCount = 0;
  const queue: QueueEntry[] = [];

  const pump = (): void => {
    while (activeCount < limit && queue.length > 0) {
      const next = queue.shift();
      if (!next) {
        return;
      }
      next.run();
    }
  };

  const schedule = <T>(
    task: (signal: AbortSignal) => Promise<T>,
    signal: AbortSignal,
  ): Promise<T> => {
    if (signal.aborted) {
      return Promise.reject(createAbortError());
    }

    return new Promise<T>((resolve, reject) => {
      let entry: QueueEntry | null = null;
      let started = false;
      let settled = false;

      const execute = (): void => {
        if (entry) {
          signal.removeEventListener("abort", entry.abortFromQueue);
          entry = null;
        }
        if (signal.aborted) {
          if (!settled) {
            settled = true;
            reject(createAbortError());
          }
          return;
        }

        started = true;
        activeCount += 1;

        let slotReleased = false;
        const releaseSlot = (): void => {
          if (slotReleased) {
            return;
          }
          slotReleased = true;
          activeCount = Math.max(0, activeCount - 1);
          pump();
        };

        Promise.resolve()
          .then(() => task(signal))
          .then(
            (value) => {
              releaseSlot();
              if (!settled) {
                settled = true;
                resolve(value);
              }
            },
            (error: unknown) => {
              releaseSlot();
              if (!settled) {
                settled = true;
                reject(error);
              }
            },
          );
      };

      const abortFromQueue = (): void => {
        if (started) {
          return;
        }
        if (entry) {
          const idx = queue.indexOf(entry);
          if (idx !== -1) {
            queue.splice(idx, 1);
          }
          entry = null;
        }
        if (!settled) {
          settled = true;
          reject(createAbortError());
        }
      };

      if (activeCount < limit && queue.length === 0) {
        execute();
        return;
      }

      entry = {
        run: execute,
        abortFromQueue,
      };
      queue.push(entry);
      signal.addEventListener("abort", abortFromQueue, { once: true });
    });
  };

  return {
    limit,
    schedule,
    getActiveCount: () => activeCount,
    getQueuedCount: () => queue.length,
  };
}

/**
 * Executes async tasks with an upper bound on simultaneous in-flight tasks.
 * When `scheduler` is provided, all tasks share its global concurrency pool.
 * Stops scheduling new tasks immediately once `signal` is aborted.
 */
export async function runWithBoundedConcurrency(
  tasks: ReadonlyArray<(signal: AbortSignal) => Promise<void>>,
  concurrency: number,
  signal: AbortSignal,
  scheduler?: ConcurrencyScheduler,
): Promise<void> {
  if (!Number.isInteger(concurrency) || concurrency < 1) {
    throw new Error("Concurrency limit must be a positive integer.");
  }
  if (tasks.length === 0 || signal.aborted) {
    return;
  }

  const effectiveScheduler =
    scheduler ?? createConcurrencyScheduler(concurrency);
  let nextIndex = 0;
  const workerCount = Math.min(concurrency, effectiveScheduler.limit, tasks.length);

  const worker = async (): Promise<void> => {
    while (!signal.aborted) {
      const currentIndex = nextIndex;
      if (currentIndex >= tasks.length) {
        return;
      }
      nextIndex += 1;
      const task = tasks[currentIndex];
      if (!task) {
        return;
      }
      try {
        await effectiveScheduler.schedule(task, signal);
      } catch (error) {
        if (signal.aborted || (error instanceof Error && error.name === "AbortError")) {
          return;
        }
        throw error;
      }
    }
  };

  await Promise.all(Array.from({ length: workerCount }, () => worker()));
}
