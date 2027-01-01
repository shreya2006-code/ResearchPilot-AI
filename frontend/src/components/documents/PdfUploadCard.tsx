import {
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileUp,
  Loader2,
  RefreshCw,
  Upload,
} from "lucide-react";
import { ApiError, isAbortError } from "../../api/client";
import { indexDocument, uploadDocument } from "../../api/documents";
import type {
  DocumentIndexResponse,
  DocumentUploadResponse,
} from "../../types/api";
import { formatBytes, formatNumber, validatePdfFile } from "../../utils/format";

export interface PdfUploadCardProps {
  title?: string;
  description?: string;
  compact?: boolean;
  onUploadComplete?: (response: DocumentUploadResponse) => void;
  onIndexComplete?: (response: DocumentIndexResponse) => void;
}

type UploadOutcome =
  | { kind: "idle" }
  | { kind: "error"; message: string; errorCode?: string }
  | {
      kind: "uploaded";
      response: DocumentUploadResponse;
      retryError?: string | null;
      indexedResult?: DocumentIndexResponse | null;
    };

export function PdfUploadCard({
  title = "Upload Research PDF",
  description = "PDF only · Max 25 MB · Up to 500 pages",
  compact = false,
  onUploadComplete,
  onIndexComplete,
}: PdfUploadCardProps) {
  const inputId = useId();
  const autoIndexId = useId();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const uploadControllerRef = useRef<AbortController | null>(null);
  const indexControllerRef = useRef<AbortController | null>(null);
  const isUploadingRef = useRef(false);
  const isRetryingIndexRef = useRef(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [autoIndex, setAutoIndex] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isRetryingIndex, setIsRetryingIndex] = useState(false);
  const [outcome, setOutcome] = useState<UploadOutcome>({ kind: "idle" });

  useEffect(() => {
    return () => {
      uploadControllerRef.current?.abort();
      indexControllerRef.current?.abort();
    };
  }, []);

  const handleFileSelection = (file: File | null) => {
    if (!file) {
      setSelectedFile(null);
      return;
    }

    const validationError = validatePdfFile(file);
    if (validationError) {
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      setOutcome({
        kind: "error",
        message: validationError,
        errorCode: "invalid_document",
      });
      return;
    }

    setSelectedFile(file);
    setOutcome({ kind: "idle" });
  };

  const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0] ?? null;
    handleFileSelection(file);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!isUploading) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (isUploading) return;
    const file = event.dataTransfer.files?.[0] ?? null;
    handleFileSelection(file);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!selectedFile || isUploadingRef.current) {
      return;
    }

    const validationError = validatePdfFile(selectedFile);
    if (validationError) {
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      setOutcome({
        kind: "error",
        message: validationError,
        errorCode: "invalid_document",
      });
      return;
    }

    const controller = new AbortController();
    uploadControllerRef.current = controller;
    isUploadingRef.current = true;
    setIsUploading(true);
    setOutcome({ kind: "idle" });

    try {
      const response = await uploadDocument(selectedFile, {
        autoIndex,
        signal: controller.signal,
      });

      if (controller.signal.aborted || uploadControllerRef.current !== controller) {
        return;
      }

      setOutcome({ kind: "uploaded", response });
      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      onUploadComplete?.(response);
    } catch (error) {
      if (
        isAbortError(error) ||
        controller.signal.aborted ||
        uploadControllerRef.current !== controller
      ) {
        return;
      }
      if (error instanceof ApiError) {
        setOutcome({
          kind: "error",
          message: error.detail,
          errorCode: error.errorCode,
        });
      } else {
        setOutcome({
          kind: "error",
          message: "Failed to upload the PDF document.",
        });
      }
    } finally {
      if (uploadControllerRef.current === controller) {
        uploadControllerRef.current = null;
        isUploadingRef.current = false;
        setIsUploading(false);
      }
    }
  };

  const handleIndexUploadedDocument = async (documentId: string) => {
    if (isRetryingIndexRef.current) return;

    const controller = new AbortController();
    indexControllerRef.current = controller;
    isRetryingIndexRef.current = true;
    setIsRetryingIndex(true);

    try {
      const indexResult = await indexDocument(documentId, {
        forceReindex: false,
        signal: controller.signal,
      });
      if (controller.signal.aborted || indexControllerRef.current !== controller) {
        return;
      }
      setOutcome((prev) =>
        prev.kind === "uploaded" && prev.response.id === documentId
          ? {
              ...prev,
              indexedResult: indexResult,
              retryError: null,
            }
          : prev,
      );
      onIndexComplete?.(indexResult);
    } catch (error) {
      if (
        isAbortError(error) ||
        controller.signal.aborted ||
        indexControllerRef.current !== controller
      ) {
        return;
      }
      const message =
        error instanceof ApiError
          ? error.detail
          : "Manual indexing failed. Please try again.";
      setOutcome((prev) =>
        prev.kind === "uploaded" && prev.response.id === documentId
          ? { ...prev, retryError: message }
          : prev,
      );
    } finally {
      if (indexControllerRef.current === controller) {
        indexControllerRef.current = null;
        isRetryingIndexRef.current = false;
        setIsRetryingIndex(false);
      }
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">{title}</h2>
          <p className="mt-0.5 text-xs text-slate-500">{description}</p>
        </div>
      </div>

      <form onSubmit={(event) => void handleSubmit(event)} className="mt-4 space-y-4">
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`rounded-lg border border-dashed transition-colors focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-500 focus-within:ring-offset-1 ${
            compact ? "p-4" : "p-6"
          } ${
            isDragging
              ? "border-indigo-500 bg-indigo-50/60"
              : "border-slate-300 bg-slate-50/70 hover:border-slate-400"
          }`}
        >
          <input
            ref={fileInputRef}
            id={inputId}
            type="file"
            accept=".pdf,application/pdf"
            disabled={isUploading}
            onChange={handleInputChange}
            className="sr-only"
          />

          <div className="flex flex-col items-center text-center">
            <div className="flex h-10 w-10 items-center justify-center rounded-full border border-slate-200 bg-white text-indigo-600 shadow-2xs">
              <FileUp className="h-5 w-5" aria-hidden="true" />
            </div>

            {selectedFile ? (
              <div className="mt-3 space-y-1">
                <p className="max-w-xs truncate text-sm font-medium text-slate-900">
                  {selectedFile.name}
                </p>
                <p className="text-xs text-slate-500">
                  {formatBytes(selectedFile.size)} · Ready to upload
                </p>
                <div className="pt-1">
                  <label
                    htmlFor={inputId}
                    className="cursor-pointer text-xs font-medium text-indigo-600 hover:text-indigo-700"
                  >
                    Choose a different PDF
                  </label>
                </div>
              </div>
            ) : (
              <div className="mt-3 space-y-1">
                <p className="text-sm text-slate-700">
                  <label
                    htmlFor={inputId}
                    className="cursor-pointer font-medium text-indigo-600 hover:text-indigo-700"
                  >
                    Select a PDF file
                  </label>{" "}
                  or drag and drop here
                </p>
                <p className="text-xs text-slate-500">
                  Text-extractable scientific papers up to 25 MB and 500 pages
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <label
            htmlFor={autoIndexId}
            className="flex cursor-pointer items-center gap-2 text-xs text-slate-700 select-none"
          >
            <input
              id={autoIndexId}
              type="checkbox"
              checked={autoIndex}
              disabled={isUploading}
              onChange={(event) => setAutoIndex(event.target.checked)}
              className="h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            <span>Automatically index into pgvector after upload</span>
          </label>

          <button
            type="submit"
            disabled={!selectedFile || isUploading}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-2xs transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isUploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                <span>
                  {autoIndex
                    ? "Uploading & indexing…"
                    : "Uploading & extracting…"}
                </span>
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" aria-hidden="true" />
                <span>Upload PDF</span>
              </>
            )}
          </button>
        </div>
      </form>

      {/* Upload validation / API error */}
      {outcome.kind === "error" ? (
        <div
          role="alert"
          className="mt-4 flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-sm text-rose-800"
        >
          <AlertCircle
            className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
            aria-hidden="true"
          />
          <div className="min-w-0 space-y-0.5">
            <p className="font-medium">
              {outcome.errorCode === "duplicate_document"
                ? "Duplicate document detected"
                : "Upload failed"}
            </p>
            <p className="text-xs leading-relaxed text-rose-700">
              {outcome.message}
            </p>
          </div>
        </div>
      ) : null}

      {/* Upload succeeded: fully indexed (initial or after retry) */}
      {outcome.kind === "uploaded" &&
      (outcome.response.indexing_status === "indexed" ||
        outcome.indexedResult) ? (
        <div
          role="status"
          className="mt-4 flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-3 text-sm text-emerald-900"
        >
          <CheckCircle2
            className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600"
            aria-hidden="true"
          />
          <div className="min-w-0 space-y-0.5">
            <p className="font-medium">
              Uploaded and indexed{" "}
              <span className="font-semibold">
                {outcome.response.original_filename}
              </span>
            </p>
            <p className="text-xs text-emerald-800">
              {formatNumber(outcome.response.page_count)} pages ·{" "}
              {formatNumber(
                outcome.indexedResult?.chunk_count ??
                  outcome.response.chunk_count,
              )}{" "}
              chunks ·{" "}
              {formatNumber(
                outcome.indexedResult?.total_tokens ??
                  outcome.response.total_tokens,
              )}{" "}
              tokens
              {(outcome.indexedResult?.embedding_model ??
              outcome.response.embedding_model)
                ? ` · ${
                    outcome.indexedResult?.embedding_model ??
                    outcome.response.embedding_model
                  }`
                : ""}
            </p>
          </div>
        </div>
      ) : null}

      {/* Upload succeeded: auto-indexing was skipped */}
      {outcome.kind === "uploaded" &&
      outcome.response.indexing_status === "skipped" &&
      !outcome.indexedResult ? (
        <div
          role="status"
          className="mt-4 rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-3 text-sm text-emerald-900"
        >
          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-start sm:justify-between">
            <div className="flex items-start gap-2.5">
              <CheckCircle2
                className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600"
                aria-hidden="true"
              />
              <div className="min-w-0 space-y-0.5">
                <p className="font-medium">
                  Uploaded{" "}
                  <span className="font-semibold">
                    {outcome.response.original_filename}
                  </span>
                </p>
                <p className="text-xs text-emerald-800">
                  {formatNumber(outcome.response.page_count)} pages extracted ·
                  Not yet indexed for semantic or BM25 retrieval.
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                void handleIndexUploadedDocument(outcome.response.id)
              }
              disabled={isRetryingIndex}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md border border-emerald-300 bg-white px-3 py-1.5 text-xs font-medium text-emerald-800 hover:bg-emerald-100/60 disabled:opacity-50"
            >
              {isRetryingIndex ? (
                <>
                  <Loader2
                    className="h-3.5 w-3.5 animate-spin"
                    aria-hidden="true"
                  />
                  <span>Indexing…</span>
                </>
              ) : (
                <span>Index Now</span>
              )}
            </button>
          </div>
          {outcome.retryError ? (
            <p className="mt-2 text-xs font-medium text-rose-700" role="alert">
              Indexing error: {outcome.retryError}
            </p>
          ) : null}
        </div>
      ) : null}

      {/* HTTP 201 Partial Success: Upload succeeded, automatic indexing failed */}
      {outcome.kind === "uploaded" &&
      outcome.response.indexing_status === "failed" &&
      !outcome.indexedResult ? (
        <div
          role="alert"
          className="mt-4 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-3 text-sm text-amber-950"
        >
          <div className="flex flex-col gap-2.5 sm:flex-row sm:items-start sm:justify-between">
            <div className="flex items-start gap-2.5">
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0 text-amber-600"
                aria-hidden="true"
              />
              <div className="min-w-0 space-y-1">
                <p className="font-medium">
                  Uploaded{" "}
                  <span className="font-semibold">
                    {outcome.response.original_filename}
                  </span>
                  , but automatic indexing failed
                </p>
                <p className="text-xs leading-relaxed text-amber-900">
                  The PDF was stored and{" "}
                  {formatNumber(outcome.response.page_count)} pages were
                  extracted, but it is not indexed yet.
                </p>
                {outcome.response.indexing_error ? (
                  <p className="text-xs text-amber-800">
                    {outcome.response.indexing_error}
                  </p>
                ) : null}
              </div>
            </div>
            <button
              type="button"
              onClick={() =>
                void handleIndexUploadedDocument(outcome.response.id)
              }
              disabled={isRetryingIndex}
              className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md border border-amber-300 bg-white px-3 py-1.5 text-xs font-medium text-amber-900 hover:bg-amber-100/70 disabled:opacity-50"
            >
              {isRetryingIndex ? (
                <>
                  <Loader2
                    className="h-3.5 w-3.5 animate-spin"
                    aria-hidden="true"
                  />
                  <span>Retrying…</span>
                </>
              ) : (
                <>
                  <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Retry Indexing</span>
                </>
              )}
            </button>
          </div>
          {outcome.retryError ? (
            <p className="mt-2 text-xs font-medium text-rose-700">
              Retry failed: {outcome.retryError}
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
