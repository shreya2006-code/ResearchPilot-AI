import { describe, expect, it } from "vitest";
import { ApiError } from "../../api/client";
import { API_LIMITS } from "../../types/api";
import {
  buildCellQuestion,
  buildSynthesisQuestion,
  COMPARISON_CONCURRENCY,
  COMPARISON_DIMENSIONS,
  createConcurrencyScheduler,
  CUSTOM_DIMENSION_ID,
  DEFAULT_SELECTED_DIMENSION_IDS,
  formatComparisonApiError,
  getCitedPapersForRun,
  hasSetupChangedFromRun,
  makeCellKey,
  MAX_COMPARISON_PAPERS,
  MAX_CUSTOM_DIMENSION_LENGTH,
  MIN_COMPARISON_PAPERS,
  normalizeCustomDimension,
  resolveSelectedDimensions,
  runWithBoundedConcurrency,
  validateCustomDimension,
  type ComparisonRunSnapshot,
} from "../comparison";

describe("comparison utilities", () => {
  it("defines 7 dimensions with exactly the 3 approved defaults", () => {
    expect(MIN_COMPARISON_PAPERS).toBe(2);
    expect(MAX_COMPARISON_PAPERS).toBe(4);
    expect(COMPARISON_CONCURRENCY).toBe(2);
    expect(COMPARISON_DIMENSIONS).toHaveLength(7);

    expect(DEFAULT_SELECTED_DIMENSION_IDS).toEqual([
      "objective",
      "methodology",
      "metrics",
    ]);

    const defaultLabels = COMPARISON_DIMENSIONS.filter(
      (d) => d.defaultSelected,
    ).map((d) => d.label);
    expect(defaultLabels).toEqual([
      "Research Objective",
      "Proposed Methodology",
      "Evaluation Metrics & Results",
    ]);
  });

  it("validates and normalizes optional custom dimensions", () => {
    expect(normalizeCustomDimension("   Training   cost \n  and FLOPs ")).toBe(
      "Training cost and FLOPs",
    );
    expect(validateCustomDimension("")).toBeNull();
    expect(validateCustomDimension("   ")).toBeNull();
    expect(
      validateCustomDimension("a".repeat(MAX_CUSTOM_DIMENSION_LENGTH)),
    ).toBeNull();
    expect(
      validateCustomDimension("a".repeat(MAX_CUSTOM_DIMENSION_LENGTH + 1)),
    ).toMatch(/300/);
  });

  it("resolves dimensions in canonical order and appends custom dimension", () => {
    const resolved = resolveSelectedDimensions(
      ["metrics", "objective"],
      "  Hardware efficiency ",
    );
    expect(resolved.map((d) => d.id)).toEqual([
      "objective",
      "metrics",
      CUSTOM_DIMENSION_ID,
    ]);
    expect(resolved[2]?.isCustom).toBe(true);
    expect(resolved[2]?.label).toBe("Hardware efficiency");

    expect(() =>
      resolveSelectedDimensions(
        ["objective"],
        "x".repeat(MAX_CUSTOM_DIMENSION_LENGTH + 1),
      ),
    ).toThrow(/300/);
  });

  it("builds cell and synthesis prompts strictly within the 2000-char API limit", () => {
    const maxCustom = "c".repeat(MAX_CUSTOM_DIMENSION_LENGTH);
    const dims = resolveSelectedDimensions(
      COMPARISON_DIMENSIONS.map((d) => d.id),
      maxCustom,
    );

    const verbosePapers = Array.from({ length: 4 }, (_, idx) => ({
      original_filename: `${"very_long_scientific_paper_title_".repeat(15)}${idx}.pdf`,
    }));

    for (const dim of dims) {
      const cellQuestion = buildCellQuestion(dim);
      expect(cellQuestion.length).toBeGreaterThan(10);
      expect(cellQuestion.length).toBeLessThanOrEqual(
        API_LIMITS.maxQuestionLength,
      );

      const synthQuestion = buildSynthesisQuestion(dim, verbosePapers);
      expect(synthQuestion.length).toBeGreaterThan(20);
      expect(synthQuestion.length).toBeLessThanOrEqual(
        API_LIMITS.maxQuestionLength,
      );
    }
  });

  it("builds collision-free cell keys and detects setup changes from frozen runs", () => {
    expect(makeCellKey("paper-1", "objective")).toBe("paper-1::objective");
    expect(makeCellKey("paper-1", "metrics")).not.toBe(
      makeCellKey("paper-2", "metrics"),
    );

    const frozenRun: ComparisonRunSnapshot = {
      runId: 1,
      papers: [
        {
          id: "p1",
          original_filename: "a.pdf",
          status: "completed",
          page_count: 10,
          file_size_bytes: 1000,
          content_type: "application/pdf",
          sha256_hash: "a".repeat(64),
          error_message: null,
          created_at: "2027-01-01T00:00:00Z",
          updated_at: "2027-01-01T00:00:00Z",
          is_indexed: true,
          chunk_count: 10,
          total_tokens: 1000,
          embedding_model: "BAAI/bge-small-en-v1.5",
        },
        {
          id: "p2",
          original_filename: "b.pdf",
          status: "completed",
          page_count: 12,
          file_size_bytes: 2000,
          content_type: "application/pdf",
          sha256_hash: "b".repeat(64),
          error_message: null,
          created_at: "2027-01-01T00:00:00Z",
          updated_at: "2027-01-01T00:00:00Z",
          is_indexed: true,
          chunk_count: 15,
          total_tokens: 1500,
          embedding_model: "BAAI/bge-small-en-v1.5",
        },
      ],
      dimensions: resolveSelectedDimensions(["objective", "methodology"], ""),
      config: { mode: "hybrid", rerank: false, topK: 6 },
      startedAt: "2027-01-01T00:00:00Z",
    };

    expect(
      hasSetupChangedFromRun(
        frozenRun,
        ["p1", "p2"],
        ["objective", "methodology"],
        "",
        { mode: "hybrid", rerank: false, topK: 6 },
      ),
    ).toBe(false);

    // Paper change
    expect(
      hasSetupChangedFromRun(
        frozenRun,
        ["p1", "p3"],
        ["objective", "methodology"],
        "",
        { mode: "hybrid", rerank: false, topK: 6 },
      ),
    ).toBe(true);

    // Dimension change
    expect(
      hasSetupChangedFromRun(
        frozenRun,
        ["p1", "p2"],
        ["objective", "methodology", "metrics"],
        "",
        { mode: "hybrid", rerank: false, topK: 6 },
      ),
    ).toBe(true);

    // Custom dimension added
    expect(
      hasSetupChangedFromRun(
        frozenRun,
        ["p1", "p2"],
        ["objective", "methodology"],
        "Memory footprint",
        { mode: "hybrid", rerank: false, topK: 6 },
      ),
    ).toBe(true);

    // Retrieval config change
    expect(
      hasSetupChangedFromRun(
        frozenRun,
        ["p1", "p2"],
        ["objective", "methodology"],
        "",
        { mode: "semantic", rerank: false, topK: 6 },
      ),
    ).toBe(true);
  });

  it("formats 429, 503, 504, and unknown errors cleanly", () => {
    const rateLimited = formatComparisonApiError(
      new ApiError({
        detail: "Too many requests.",
        status: 429,
        errorCode: "rate_limited",
      }),
    );
    expect(rateLimited.httpStatus).toBe(429);
    expect(rateLimited.message).toMatch(/retry/i);

    const unavailable = formatComparisonApiError(
      new ApiError({
        detail: "LLM service unavailable.",
        status: 503,
        errorCode: "llm_unavailable",
      }),
    );
    expect(unavailable.httpStatus).toBe(503);
    expect(unavailable.message).toContain("LLM service unavailable.");

    const timedOut = formatComparisonApiError(
      new ApiError({
        detail: "Gateway timeout.",
        status: 504,
        errorCode: "llm_timeout",
      }),
    );
    expect(timedOut.httpStatus).toBe(504);
    expect(timedOut.message).toContain("Gateway timeout.");

    const unknown = formatComparisonApiError(new Error("secret internal stack"));
    expect(unknown.httpStatus).toBe(0);
    expect(unknown.message).not.toContain("secret internal stack");
  });

  it("runs tasks with strict bounded concurrency and stops scheduling on abort", async () => {
    let active = 0;
    let maxObserved = 0;
    const completed: number[] = [];

    const tasks = Array.from({ length: 6 }, (_, index) => async () => {
      active += 1;
      maxObserved = Math.max(maxObserved, active);
      await new Promise((resolve) => setTimeout(resolve, 10));
      completed.push(index);
      active -= 1;
    });

    const controller = new AbortController();
    await runWithBoundedConcurrency(tasks, 2, controller.signal);

    expect(maxObserved).toBe(2);
    expect(completed).toHaveLength(6);

    // Verify abort stops queued tasks from starting
    const abortController = new AbortController();
    const started: number[] = [];
    const abortableTasks = Array.from({ length: 6 }, (_, index) => async () => {
      started.push(index);
      if (index === 0) {
        abortController.abort();
      }
      await new Promise((resolve) => setTimeout(resolve, 5));
    });

    await runWithBoundedConcurrency(abortableTasks, 2, abortController.signal);
    expect(started.length).toBeLessThanOrEqual(2);
  });

  it("shares concurrency cap across heterogeneous tasks, cancels queued work before start, and releases aborted fetch-like tasks on settlement", async () => {
    const scheduler = createConcurrencyScheduler(2);
    let active = 0;
    let maxActive = 0;

    const resolvers = new Map<string, () => void>();
    const startedIds: string[] = [];

    const makeAbortAwareTask =
      (id: string) => (signal: AbortSignal) =>
        new Promise<void>((resolve, reject) => {
          startedIds.push(id);
          active += 1;
          maxActive = Math.max(maxActive, active);

          let done = false;
          const finish = (cb: () => void) => {
            if (done) return;
            done = true;
            signal.removeEventListener("abort", onAbort);
            active -= 1;
            cb();
          };

          const onAbort = () => {
            const abortErr = new Error("Aborted");
            abortErr.name = "AbortError";
            finish(() => reject(abortErr));
          };

          if (signal.aborted) {
            onAbort();
            return;
          }
          signal.addEventListener("abort", onAbort, { once: true });
          resolvers.set(id, () => finish(resolve));
        });

    const c1 = new AbortController();
    const c2 = new AbortController();
    const c3QueuedCancel = new AbortController();
    const c4 = new AbortController();

    const p1 = scheduler.schedule(makeAbortAwareTask("t1"), c1.signal);
    const p2 = scheduler.schedule(makeAbortAwareTask("t2"), c2.signal);
    const p3 = scheduler.schedule(
      makeAbortAwareTask("t3-cancelled"),
      c3QueuedCancel.signal,
    );
    const p4 = scheduler.schedule(makeAbortAwareTask("t4"), c4.signal);

    // Wait a microtask so t1 & t2 enter task body
    await Promise.resolve();
    expect(maxActive).toBe(2);
    expect(startedIds).toEqual(["t1", "t2"]);
    expect(scheduler.getActiveCount()).toBe(2);
    expect(scheduler.getQueuedCount()).toBe(2);

    // Cancel queued task t3 before it ever starts
    c3QueuedCancel.abort();
    await expect(p3).rejects.toMatchObject({ name: "AbortError" });
    expect(startedIds).not.toContain("t3-cancelled");
    expect(scheduler.getQueuedCount()).toBe(1);

    // Abort in-flight fetch-like task t1 -> rejects with AbortError and releases slot
    c1.abort();
    await expect(p1).rejects.toMatchObject({ name: "AbortError" });

    // Slot release starts queued t4 while maxActive stays strictly <= 2
    await Promise.resolve();
    expect(startedIds).toEqual(["t1", "t2", "t4"]);
    expect(scheduler.getActiveCount()).toBe(2);
    expect(maxActive).toBe(2);

    // Complete remaining tasks and verify slot count returns cleanly to 0
    resolvers.get("t2")?.();
    resolvers.get("t4")?.();
    await Promise.all([p2, p4]);
    expect(maxActive).toBe(2);
    expect(scheduler.getActiveCount()).toBe(0);
    expect(scheduler.getQueuedCount()).toBe(0);
  });

  it("retains the slot for an unsettled aborted task until settlement and releases slots on sync throws, rejections, and successes", async () => {
    const scheduler = createConcurrencyScheduler(2);
    let active = 0;
    let maxActive = 0;
    const started: string[] = [];
    const settlers = new Map<string, () => void>();

    const c1 = new AbortController();
    const c2 = new AbortController();
    const c3 = new AbortController();

    // t1 deliberately ignores AbortSignal and remains unsettled
    const p1 = scheduler.schedule(async () => {
      started.push("t1");
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise<void>((resolve) => {
        settlers.set("t1", () => {
          active -= 1;
          resolve();
        });
      });
    }, c1.signal);

    const p2 = scheduler.schedule(async () => {
      started.push("t2");
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise<void>((resolve) => {
        settlers.set("t2", () => {
          active -= 1;
          resolve();
        });
      });
    }, c2.signal);

    const p3 = scheduler.schedule(async () => {
      started.push("t3");
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise<void>((resolve) => {
        settlers.set("t3", () => {
          active -= 1;
          resolve();
        });
      });
    }, c3.signal);

    await Promise.resolve();
    expect(started).toEqual(["t1", "t2"]);
    expect(scheduler.getActiveCount()).toBe(2);
    expect(scheduler.getQueuedCount()).toBe(1);

    // Abort t1 while it stays unsettled -> MUST NOT start queued t3 early!
    c1.abort();
    await Promise.resolve();
    await Promise.resolve();
    expect(started).toEqual(["t1", "t2"]);
    expect(active).toBe(2);
    expect(maxActive).toBe(2);
    expect(scheduler.getActiveCount()).toBe(2);
    expect(scheduler.getQueuedCount()).toBe(1);

    // Only once t1 actually settles does t3 start
    settlers.get("t1")?.();
    await p1;
    await Promise.resolve();
    expect(started).toEqual(["t1", "t2", "t3"]);
    expect(maxActive).toBe(2);
    expect(scheduler.getActiveCount()).toBe(2);
    expect(scheduler.getQueuedCount()).toBe(0);

    settlers.get("t2")?.();
    settlers.get("t3")?.();
    await Promise.all([p2, p3]);
    expect(scheduler.getActiveCount()).toBe(0);

    // Synchronous throw, async rejection, and normal completion all release slots cleanly
    const cSync = new AbortController();
    const cAsync = new AbortController();
    const cOk = new AbortController();

    const pSync = scheduler.schedule(() => {
      throw new Error("sync boom");
    }, cSync.signal);
    const pAsync = scheduler.schedule(async () => {
      throw new Error("async boom");
    }, cAsync.signal);
    const pOk = scheduler.schedule(async () => "ok", cOk.signal);

    await expect(pSync).rejects.toThrow("sync boom");
    await expect(pAsync).rejects.toThrow("async boom");
    await expect(pOk).resolves.toBe("ok");
    expect(scheduler.getActiveCount()).toBe(0);
    expect(scheduler.getQueuedCount()).toBe(0);
    expect(maxActive).toBe(2);
  });

  it("attributes synthesis citations by distinct document_id within the frozen run and ignores unselected documents", () => {
    const runPapers = [
      { id: "doc-1", original_filename: "manuscript.pdf" },
      { id: "doc-2", original_filename: "manuscript.pdf" },
    ];

    const cited = getCitedPapersForRun(
      [
        {
          source_label: "S1",
          document_id: "doc-1",
          chunk_id: "c1",
          original_filename: "manuscript.pdf",
          chunk_index: 0,
          page_start: 1,
          page_end: 1,
          page_numbers: [1],
          page_spans: [],
          quote: "Quote A",
        },
        {
          source_label: "S2",
          document_id: "doc-1",
          chunk_id: "c2",
          original_filename: "manuscript.pdf",
          chunk_index: 1,
          page_start: 2,
          page_end: 2,
          page_numbers: [2],
          page_spans: [],
          quote: "Quote A2",
        },
        {
          source_label: "S3",
          document_id: "doc-2",
          chunk_id: "c3",
          original_filename: "manuscript.pdf",
          chunk_index: 0,
          page_start: 1,
          page_end: 1,
          page_numbers: [1],
          page_spans: [],
          quote: "Quote B",
        },
        {
          source_label: "S4",
          document_id: "doc-outside",
          chunk_id: "c4",
          original_filename: "unselected.pdf",
          chunk_index: 0,
          page_start: 1,
          page_end: 1,
          page_numbers: [1],
          page_spans: [],
          quote: "Outside quote",
        },
      ],
      runPapers,
    );

    expect(cited).toEqual([
      { documentId: "doc-1", filename: "manuscript.pdf" },
      { documentId: "doc-2", filename: "manuscript.pdf" },
    ]);
  });
});
