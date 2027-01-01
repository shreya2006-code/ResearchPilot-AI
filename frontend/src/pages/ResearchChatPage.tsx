import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import {
  AlertCircle,
  AlertTriangle,
  BookOpen,
  Bot,
  Info,
  Loader2,
  MessageSquareText,
  RefreshCw,
  Send,
  ShieldAlert,
  Square,
  Trash2,
  User,
} from "lucide-react";
import { Link } from "react-router-dom";
import { ApiError, isAbortError } from "../api/client";
import { listDocuments } from "../api/documents";
import { askQuestion } from "../api/qa";
import { CitationText } from "../components/chat/CitationText";
import {
  EvidencePanel,
  type EvidenceTab,
  type InspectableTurn,
} from "../components/chat/EvidencePanel";
import { ResearchControls } from "../components/chat/ResearchControls";
import { StatusBadge, type StatusTone } from "../components/common/StatusBadge";
import { PageHeader } from "../components/layout/PageHeader";
import {
  API_LIMITS,
  type AnswerStatus,
  type DocumentDetailResponse,
  type QAResponse,
  type RetrievalMode,
} from "../types/api";
import { formatNumber } from "../utils/format";

interface TurnRequestConfig {
  mode: RetrievalMode;
  rerank: boolean;
  topK: number;
  documentIds: string[];
  scopeLabel: string;
}

type ChatTurn =
  | {
      id: string;
      question: string;
      config: TurnRequestConfig;
      state: "loading";
    }
  | {
      id: string;
      question: string;
      config: TurnRequestConfig;
      state: "success";
      response: QAResponse;
    }
  | {
      id: string;
      question: string;
      config: TurnRequestConfig;
      state: "error";
      errorMessage: string;
      errorCode: string;
    }
  | {
      id: string;
      question: string;
      config: TurnRequestConfig;
      state: "cancelled";
    };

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

function getAnswerStatusPresentation(status: AnswerStatus): {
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

export function ResearchChatPage() {
  const composerId = useId();

  // Document list for optional scoping
  const [documents, setDocuments] = useState<DocumentDetailResponse[]>([]);
  const [totalDocuments, setTotalDocuments] = useState(0);
  const [isLoadingDocuments, setIsLoadingDocuments] = useState(true);
  const [documentsError, setDocumentsError] = useState<string | null>(null);
  const docsControllerRef = useRef<AbortController | null>(null);
  const docsSeqRef = useRef(0);

  // Retrieval & QA controls
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<string[]>([]);
  const [mode, setMode] = useState<RetrievalMode>("hybrid");
  const [rerank, setRerank] = useState<boolean>(false);
  const [topK, setTopK] = useState<number>(API_LIMITS.defaultQaTopK);

  // Session-only chat state
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState<string>("");
  const [composerError, setComposerError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [sessionAnnouncement, setSessionAnnouncement] = useState<string>("");

  // Evidence panel state
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null);
  const [evidenceTab, setEvidenceTab] = useState<EvidenceTab>("citations");
  const [highlightedLabel, setHighlightedLabel] = useState<string | null>(null);
  const [navigationNonce, setNavigationNonce] = useState<number>(0);
  const [isDesktop, setIsDesktop] = useState<boolean>(getIsDesktopViewport);
  const [mobileEvidenceOpen, setMobileEvidenceOpen] = useState<boolean>(false);

  const isMobileDrawerOpen = !isDesktop && mobileEvidenceOpen;

  // Concurrency, cancellation & mobile drawer focus refs
  const qaControllerRef = useRef<AbortController | null>(null);
  const qaSeqRef = useRef(0);
  const isSubmittingRef = useRef(false);
  const activeQuestionRef = useRef<string | null>(null);
  const isMountedRef = useRef(true);
  const turnCounterRef = useRef(0);
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const drawerCloseButtonRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const wasMobileDrawerOpenRef = useRef(false);
  const focusCloseOnDrawerOpenRef = useRef(true);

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
      // Prune any previously selected IDs that are no longer indexed/available
      const validIndexedIds = new Set(
        response.items
          .filter((d) => d.status === "completed" && d.is_indexed)
          .map((d) => d.id),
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
      qaControllerRef.current?.abort();
      qaSeqRef.current += 1;
    };
  }, [loadDocuments]);

  useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return;
    }
    const mediaQuery = window.matchMedia(DESKTOP_BREAKPOINT_QUERY);
    setIsDesktop(mediaQuery.matches);

    const handleViewportChange = (event: MediaQueryListEvent) => {
      setIsDesktop(event.matches);
      if (event.matches) {
        setMobileEvidenceOpen(false);
      }
    };

    mediaQuery.addEventListener("change", handleViewportChange);
    return () => {
      mediaQuery.removeEventListener("change", handleViewportChange);
    };
  }, []);

  useEffect(() => {
    if (isMobileDrawerOpen && !wasMobileDrawerOpenRef.current) {
      previousFocusRef.current =
        document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null;
      if (focusCloseOnDrawerOpenRef.current) {
        drawerCloseButtonRef.current?.focus();
      }
    } else if (!isMobileDrawerOpen && wasMobileDrawerOpenRef.current) {
      if (previousFocusRef.current?.isConnected) {
        previousFocusRef.current.focus();
      }
      previousFocusRef.current = null;
    }
    wasMobileDrawerOpenRef.current = isMobileDrawerOpen;
  }, [isMobileDrawerOpen]);

  useEffect(() => {
    if (!isMobileDrawerOpen) return;
    const handleKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        setMobileEvidenceOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isMobileDrawerOpen]);

  const indexedDocuments = useMemo(
    () =>
      documents.filter((doc) => doc.status === "completed" && doc.is_indexed),
    [documents],
  );

  const handleRerankChange = (enabled: boolean) => {
    setRerank(enabled);
    if (enabled && topK > API_LIMITS.rerankerCandidateLimit) {
      setTopK(API_LIMITS.rerankerCandidateLimit);
    }
  };

  const buildCurrentConfig = (): TurnRequestConfig => {
    const cleanIds = [...selectedDocumentIds];
    const effectiveTopK = rerank
      ? Math.min(topK, API_LIMITS.rerankerCandidateLimit)
      : Math.min(topK, API_LIMITS.maxRetrievalTopK);
    const scopeLabel =
      cleanIds.length === 0
        ? "Corpus-wide"
        : `${cleanIds.length} selected ${cleanIds.length === 1 ? "paper" : "papers"}`;
    return {
      mode,
      rerank,
      topK: effectiveTopK,
      documentIds: cleanIds,
      scopeLabel,
    };
  };

  const executeQuestion = useCallback(
    async (rawQuestion: string, config: TurnRequestConfig) => {
      const cleanedQuestion = rawQuestion.trim();
      if (!cleanedQuestion) {
        setComposerError("Enter a scientific question before submitting.");
        return;
      }
      if (cleanedQuestion.length > API_LIMITS.maxQuestionLength) {
        setComposerError(
          `Question must not exceed ${API_LIMITS.maxQuestionLength} characters.`,
        );
        return;
      }
      if (isSubmittingRef.current) {
        return;
      }

      setComposerError(null);

      const controller = new AbortController();
      qaControllerRef.current = controller;
      const seq = ++qaSeqRef.current;
      isSubmittingRef.current = true;
      activeQuestionRef.current = cleanedQuestion;
      setIsSubmitting(true);

      const turnId = `turn-${++turnCounterRef.current}`;
      setTurns((prev) => [
        ...prev,
        {
          id: turnId,
          question: cleanedQuestion,
          config,
          state: "loading",
        },
      ]);
      setSessionAnnouncement("Retrieving passages and generating answer.");

      try {
        const response = await askQuestion(
          {
            question: cleanedQuestion,
            mode: config.mode,
            top_k: config.topK,
            rerank: config.rerank,
            include_retrieved_chunks: true,
            ...(config.documentIds.length > 0
              ? { document_ids: config.documentIds }
              : {}),
          },
          controller.signal,
        );

        if (
          !isMountedRef.current ||
          controller.signal.aborted ||
          qaSeqRef.current !== seq
        ) {
          return;
        }

        setTurns((prev) =>
          prev.map((turn) =>
            turn.id === turnId
              ? {
                  id: turn.id,
                  question: turn.question,
                  config: turn.config,
                  state: "success",
                  response,
                }
              : turn,
          ),
        );
        setActiveTurnId(turnId);
        setHighlightedLabel(response.citations[0]?.source_label ?? null);
        setEvidenceTab(
          response.citations.length > 0
            ? "citations"
            : response.retrieved_chunks && response.retrieved_chunks.length > 0
              ? "retrieved"
              : "citations",
        );
        setSessionAnnouncement(
          response.status === "insufficient_evidence"
            ? "Answer complete: insufficient evidence in indexed passages."
            : `Answer complete with ${response.citations.length} verified citations.`,
        );
      } catch (error) {
        if (
          !isMountedRef.current ||
          isAbortError(error) ||
          controller.signal.aborted ||
          qaSeqRef.current !== seq
        ) {
          return;
        }

        const errorMessage =
          error instanceof ApiError
            ? error.detail
            : "An unexpected error occurred while generating the answer.";
        const errorCode =
          error instanceof ApiError ? error.errorCode : "request_failed";

        setTurns((prev) =>
          prev.map((turn) =>
            turn.id === turnId
              ? {
                  id: turn.id,
                  question: turn.question,
                  config: turn.config,
                  state: "error",
                  errorMessage,
                  errorCode,
                }
              : turn,
          ),
        );
        setSessionAnnouncement(`Question failed: ${errorMessage}`);
      } finally {
        if (isMountedRef.current && qaSeqRef.current === seq) {
          qaControllerRef.current = null;
          isSubmittingRef.current = false;
          activeQuestionRef.current = null;
          setIsSubmitting(false);
        }
      }
    },
    [],
  );

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const cleaned = draft.trim();
    if (!cleaned) {
      setComposerError("Enter a scientific question before submitting.");
      return;
    }
    if (cleaned.length > API_LIMITS.maxQuestionLength) {
      setComposerError(
        `Question must not exceed ${API_LIMITS.maxQuestionLength} characters.`,
      );
      return;
    }
    const config = buildCurrentConfig();
    setDraft("");
    void executeQuestion(cleaned, config);
  };

  const handleComposerKeyDown = (
    event: KeyboardEvent<HTMLTextAreaElement>,
  ) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      if (isSubmittingRef.current) {
        return;
      }
      const cleaned = draft.trim();
      if (!cleaned) {
        setComposerError("Enter a scientific question before submitting.");
        return;
      }
      if (cleaned.length > API_LIMITS.maxQuestionLength) {
        setComposerError(
          `Question must not exceed ${API_LIMITS.maxQuestionLength} characters.`,
        );
        return;
      }
      const config = buildCurrentConfig();
      setDraft("");
      void executeQuestion(cleaned, config);
    }
  };

  const handleCancelRequest = () => {
    if (!isSubmittingRef.current) return;

    const cancelledQuestion = activeQuestionRef.current;
    qaControllerRef.current?.abort();
    qaControllerRef.current = null;
    qaSeqRef.current += 1;
    isSubmittingRef.current = false;
    activeQuestionRef.current = null;
    setIsSubmitting(false);

    setTurns((prev) =>
      prev.map((turn) =>
        turn.state === "loading"
          ? {
              id: turn.id,
              question: turn.question,
              config: turn.config,
              state: "cancelled",
            }
          : turn,
      ),
    );

    if (cancelledQuestion && !draftRef.current.trim()) {
      setDraft(cancelledQuestion);
    }
    setSessionAnnouncement("Question request cancelled.");
  };

  const handleClearSession = () => {
    if (isSubmittingRef.current) {
      qaControllerRef.current?.abort();
      qaControllerRef.current = null;
      qaSeqRef.current += 1;
      isSubmittingRef.current = false;
      activeQuestionRef.current = null;
      setIsSubmitting(false);
    }
    setTurns([]);
    setActiveTurnId(null);
    setHighlightedLabel(null);
    setEvidenceTab("citations");
    setMobileEvidenceOpen(false);
    setComposerError(null);
    setSessionAnnouncement("Chat session cleared.");
  };

  const handleSelectCitation = (turnId: string, sourceLabel: string) => {
    setActiveTurnId(turnId);
    setEvidenceTab("citations");
    setHighlightedLabel(sourceLabel);
    setNavigationNonce((n) => n + 1);
    if (!isDesktop) {
      focusCloseOnDrawerOpenRef.current = false;
      setMobileEvidenceOpen(true);
    }
  };

  const handleInspectTurn = (turnId: string, response: QAResponse) => {
    setActiveTurnId(turnId);
    setHighlightedLabel(response.citations[0]?.source_label ?? null);
    setEvidenceTab(
      response.citations.length > 0
        ? "citations"
        : response.retrieved_chunks && response.retrieved_chunks.length > 0
          ? "retrieved"
          : "citations",
    );
    if (!isDesktop) {
      focusCloseOnDrawerOpenRef.current = true;
      setMobileEvidenceOpen(true);
    }
  };

  const inspectedTurn: InspectableTurn | null = useMemo(() => {
    if (!activeTurnId) return null;
    const match = turns.find(
      (turn): turn is Extract<ChatTurn, { state: "success" }> =>
        turn.id === activeTurnId && turn.state === "success",
    );
    if (!match) return null;
    return {
      id: match.id,
      question: match.question,
      response: match.response,
    };
  }, [turns, activeTurnId]);

  const draftLength = draft.length;
  const remainingChars = API_LIMITS.maxQuestionLength - draftLength;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Research Chat"
        description="Ask grounded scientific questions across your indexed papers and verify every claim against page-level source passages."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            {!isDesktop && inspectedTurn ? (
              <button
                type="button"
                onClick={() => {
                  focusCloseOnDrawerOpenRef.current = true;
                  setMobileEvidenceOpen(true);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-2 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
              >
                <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
                <span>
                  Evidence ({inspectedTurn.response.citations.length})
                </span>
              </button>
            ) : null}
            <button
              type="button"
              onClick={handleClearSession}
              disabled={turns.length === 0 && !isSubmitting}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 shadow-2xs transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Clear Session</span>
            </button>
          </div>
        }
      />

      {/* Screen-reader live status announcements */}
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {sessionAnnouncement}
      </div>

      {/* Research Controls */}
      <ResearchControls
        documents={documents}
        totalDocuments={totalDocuments}
        isLoadingDocuments={isLoadingDocuments}
        documentsError={documentsError}
        onRetryDocuments={() => void loadDocuments()}
        selectedDocumentIds={selectedDocumentIds}
        onChangeSelectedDocumentIds={setSelectedDocumentIds}
        mode={mode}
        onChangeMode={setMode}
        rerank={rerank}
        onChangeRerank={handleRerankChange}
        topK={topK}
        onChangeTopK={setTopK}
        disabled={isSubmitting}
      />

      {/* Empty / Unindexed Corpus Notice */}
      {!isLoadingDocuments && !documentsError && indexedDocuments.length === 0 ? (
        <div
          role="status"
          className="flex flex-col gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-950 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-2">
            <Info
              className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
              aria-hidden="true"
            />
            <p className="leading-relaxed">
              {documents.length === 0
                ? "No research papers are uploaded yet. Upload and index PDFs before asking questions."
                : `You have ${formatNumber(documents.length)} uploaded ${
                    documents.length === 1 ? "document" : "documents"
                  }, but none are indexed yet. Index completed papers to enable retrieval and grounded answers.`}
            </p>
          </div>
          <Link
            to="/documents"
            className="inline-flex shrink-0 items-center justify-center rounded-md border border-amber-300 bg-white px-3 py-1.5 font-medium text-amber-900 hover:bg-amber-100/70"
          >
            Go to Document Library
          </Link>
        </div>
      ) : null}

      {/* Main Split Layout: Chat + Persistent Desktop Evidence Panel */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left: Chat Thread + Composer */}
        <section
          aria-label="Research conversation"
          aria-hidden={isMobileDrawerOpen ? true : undefined}
          className="flex min-h-[34rem] flex-col rounded-xl border border-slate-200 bg-white shadow-2xs xl:col-span-7"
        >
          {/* Independent-turn disclosure bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50/70 px-4 py-2.5 text-[11px] text-slate-600">
            <span>
              Session-only history · Each question is answered independently from
              indexed research passages.
            </span>
            <span className="font-medium text-slate-500">
              {turns.length} {turns.length === 1 ? "turn" : "turns"}
            </span>
          </div>

          {/* Conversation messages */}
          <div className="flex-1 space-y-5 overflow-y-auto p-4 sm:p-5">
            {turns.length === 0 ? (
              <div className="flex h-full min-h-[18rem] flex-col items-center justify-center text-center">
                <div className="flex h-12 w-12 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-indigo-600">
                  <MessageSquareText className="h-5 w-5" aria-hidden="true" />
                </div>
                <h2 className="mt-3 text-sm font-semibold text-slate-900">
                  Ask a grounded research question
                </h2>
                <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
                  Questions are answered solely from retrieved passages in your
                  indexed PDFs, with server-verified inline citations linked to
                  source pages.
                </p>
              </div>
            ) : (
              turns.map((turn) => {
                const isSelectedTurn = activeTurnId === turn.id;
                return (
                  <div key={turn.id} className="space-y-3">
                    {/* User Question Bubble */}
                    <div className="flex justify-end">
                      <div className="max-w-[88%] rounded-xl border border-indigo-200 bg-indigo-50/70 px-4 py-3 text-sm text-slate-900">
                        <div className="mb-1 flex items-center gap-1.5 text-[11px] font-medium text-indigo-700">
                          <User className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Question</span>
                          <span className="text-indigo-400">·</span>
                          <span className="text-indigo-600/90">
                            {turn.config.scopeLabel} · {turn.config.mode}
                            {turn.config.rerank ? " + rerank" : ""} · top-k{" "}
                            {turn.config.topK}
                          </span>
                        </div>
                        <p className="whitespace-pre-wrap leading-relaxed">
                          {turn.question}
                        </p>
                      </div>
                    </div>

                    {/* Assistant Response / Loading / Error / Cancelled */}
                    {turn.state === "loading" ? (
                      <div
                        role="status"
                        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3.5 text-sm text-slate-700"
                      >
                        <div className="flex items-center gap-2.5">
                          <Loader2
                            className="h-4 w-4 animate-spin text-indigo-600"
                            aria-hidden="true"
                          />
                          <span>
                            Retrieving passages and generating grounded answer…
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={handleCancelRequest}
                          className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                        >
                          <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                          <span>Cancel</span>
                        </button>
                      </div>
                    ) : turn.state === "cancelled" ? (
                      <div
                        role="status"
                        className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-600"
                      >
                        <span>Request cancelled before a response arrived.</span>
                        <button
                          type="button"
                          disabled={isSubmitting}
                          onClick={() =>
                            void executeQuestion(turn.question, turn.config)
                          }
                          className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
                        >
                          <RefreshCw className="h-3 w-3" aria-hidden="true" />
                          <span>Retry</span>
                        </button>
                      </div>
                    ) : turn.state === "error" ? (
                      <div
                        role="alert"
                        className="flex flex-col gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3.5 text-sm text-rose-800 sm:flex-row sm:items-start sm:justify-between"
                      >
                        <div className="flex items-start gap-2.5">
                          <AlertCircle
                            className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
                            aria-hidden="true"
                          />
                          <div className="space-y-0.5">
                            <p className="text-xs font-semibold text-rose-900">
                              Unable to generate answer
                            </p>
                            <p className="text-xs leading-relaxed text-rose-800">
                              {turn.errorMessage}
                            </p>
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={isSubmitting}
                          onClick={() =>
                            void executeQuestion(turn.question, turn.config)
                          }
                          className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100/60 disabled:opacity-50"
                        >
                          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                          <span>Retry</span>
                        </button>
                      </div>
                    ) : (
                      (() => {
                        const { response } = turn;
                        const statusMeta = getAnswerStatusPresentation(
                          response.status,
                        );
                        const isInsufficient =
                          response.status === "insufficient_evidence";
                        const isPartial = response.status === "partial";

                        return (
                          <article
                            aria-label={`Assistant answer (${statusMeta.label})`}
                            className={`rounded-xl border px-4 py-4 transition-colors ${
                              isInsufficient
                                ? "border-dashed border-amber-300 bg-amber-50/40"
                                : isSelectedTurn
                                  ? "border-indigo-200 bg-white ring-1 ring-indigo-200/70"
                                  : "border-slate-200 bg-white"
                            }`}
                          >
                            {/* Header row: Generated Answer label + AnswerStatus badge */}
                            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                              <div className="flex items-center gap-2">
                                {isInsufficient ? (
                                  <ShieldAlert
                                    className="h-4 w-4 text-amber-600"
                                    aria-hidden="true"
                                  />
                                ) : (
                                  <Bot
                                    className="h-4 w-4 text-indigo-600"
                                    aria-hidden="true"
                                  />
                                )}
                                <span className="text-xs font-semibold text-slate-800">
                                  {isInsufficient
                                    ? "Insufficient Evidence"
                                    : "Generated Answer"}
                                </span>
                                <StatusBadge
                                  label={statusMeta.label}
                                  tone={statusMeta.tone}
                                />
                              </div>

                              <button
                                type="button"
                                onClick={() =>
                                  handleInspectTurn(turn.id, response)
                                }
                                className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                              >
                                <BookOpen
                                  className="h-3 w-3 text-indigo-600"
                                  aria-hidden="true"
                                />
                                <span>
                                  Inspect Evidence ({response.citations.length})
                                </span>
                              </button>
                            </div>

                            {isPartial ? (
                              <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                                <AlertTriangle
                                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600"
                                  aria-hidden="true"
                                />
                                <span>
                                  Partial evidence: the indexed passages only
                                  partially address this question. Review cited
                                  sources before drawing conclusions.
                                </span>
                              </div>
                            ) : null}

                            {isInsufficient ? (
                              <div className="mb-2 text-xs font-medium text-amber-900">
                                The retrieved passages did not provide enough
                                verified evidence to answer this question.
                              </div>
                            ) : null}

                            {/* Answer Body with Interactive Verified Citations */}
                            <CitationText
                              answer={response.answer}
                              citations={response.citations}
                              activeCitationLabel={
                                isSelectedTurn ? highlightedLabel : null
                              }
                              onSelectCitation={(label) =>
                                handleSelectCitation(turn.id, label)
                              }
                            />

                            {/* Response Metadata Footer */}
                            <div className="mt-3.5 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500">
                              <span>Mode: {response.retrieval_mode}</span>
                              {response.reranked ? (
                                <span>
                                  Reranked
                                  {response.rerank_model
                                    ? ` (${response.rerank_model})`
                                    : ""}
                                </span>
                              ) : null}
                              <span>
                                Context: {formatNumber(response.context_chunk_count)}{" "}
                                {response.context_chunk_count === 1
                                  ? "chunk"
                                  : "chunks"}{" "}
                                ({formatNumber(response.context_token_count)}{" "}
                                tokens)
                              </span>
                              {response.llm_model ? (
                                <span className="font-mono">
                                  {response.llm_model}
                                </span>
                              ) : null}
                              {response.usage?.total_tokens != null ? (
                                <span>
                                  LLM: {formatNumber(response.usage.total_tokens)}{" "}
                                  tokens
                                </span>
                              ) : null}
                            </div>
                          </article>
                        );
                      })()
                    )}
                  </div>
                );
              })
            )}
          </div>

          {/* Question Composer */}
          <form
            onSubmit={handleSubmit}
            className="border-t border-slate-200 bg-slate-50/70 p-4"
          >
            <label htmlFor={composerId} className="sr-only">
              Ask a scientific research question
            </label>
            <textarea
              id={composerId}
              rows={3}
              value={draft}
              maxLength={API_LIMITS.maxQuestionLength}
              disabled={isSubmitting}
              onChange={(event) => {
                setDraft(event.target.value);
                if (composerError) setComposerError(null);
              }}
              onKeyDown={handleComposerKeyDown}
              placeholder="Ask a specific question about your indexed research papers… (Enter to submit, Shift+Enter for a new line)"
              className="w-full resize-y rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/25 focus:outline-none disabled:bg-slate-100 disabled:text-slate-500"
            />

            {composerError ? (
              <p role="alert" className="mt-1.5 text-xs text-rose-700">
                {composerError}
              </p>
            ) : null}

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
              <span
                className={`text-[11px] ${
                  remainingChars < 100
                    ? "font-medium text-amber-700"
                    : "text-slate-500"
                }`}
              >
                {formatNumber(draftLength)} /{" "}
                {formatNumber(API_LIMITS.maxQuestionLength)} characters · Enter
                to send, Shift+Enter for newline
              </span>

              <div className="flex items-center gap-2">
                {isSubmitting ? (
                  <button
                    type="button"
                    onClick={handleCancelRequest}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-100"
                  >
                    <Square className="h-3 w-3 fill-current" aria-hidden="true" />
                    <span>Cancel</span>
                  </button>
                ) : null}
                <button
                  type="submit"
                  disabled={isSubmitting || !draft.trim()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white shadow-2xs transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isSubmitting ? (
                    <>
                      <Loader2
                        className="h-3.5 w-3.5 animate-spin"
                        aria-hidden="true"
                      />
                      <span>Answering…</span>
                    </>
                  ) : (
                    <>
                      <Send className="h-3.5 w-3.5" aria-hidden="true" />
                      <span>Ask Question</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          </form>
        </section>

        {/* Right: Single-instance Evidence Panel (sticky split pane on xl+, modal dialog drawer below xl) */}
        <div
          role={isMobileDrawerOpen ? "dialog" : undefined}
          aria-modal={isMobileDrawerOpen ? true : undefined}
          aria-label={isMobileDrawerOpen ? "Source evidence drawer" : undefined}
          className={
            isMobileDrawerOpen
              ? "fixed inset-0 z-40 flex justify-end"
              : "hidden xl:sticky xl:top-20 xl:col-span-5 xl:block xl:h-[calc(100vh-8rem)]"
          }
        >
          {isMobileDrawerOpen ? (
            <div
              className="fixed inset-0 bg-slate-900/40"
              onClick={() => setMobileEvidenceOpen(false)}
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
              onCloseMobile={
                isMobileDrawerOpen
                  ? () => setMobileEvidenceOpen(false)
                  : undefined
              }
              closeButtonRef={drawerCloseButtonRef}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
