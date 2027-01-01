import {
  API_LIMITS,
  type DocumentDetailResponse,
  type DocumentStatus,
} from "../types/api";
import type { StatusTone } from "../components/common/StatusBadge";

const MAX_FILENAME_LENGTH = 255;

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "—";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  const kb = bytes / 1024;
  if (kb < 1024) {
    return `${kb.toFixed(kb >= 100 ? 0 : 1)} KB`;
  }
  const mb = kb / 1024;
  return `${mb.toFixed(mb >= 100 ? 0 : 2)} MB`;
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat("en-US").format(value);
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return new Intl.DateTimeFormat("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

export function formatShortDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return new Intl.DateTimeFormat("en-US", {
    year: "numeric",
    month: "short",
    day: "numeric",
  }).format(date);
}

export function getDocumentStatusMeta(status: DocumentStatus): {
  label: string;
  tone: StatusTone;
} {
  switch (status) {
    case "completed":
      return { label: "Completed", tone: "success" };
    case "processing":
      return { label: "Processing", tone: "accent" };
    case "pending":
      return { label: "Pending", tone: "warning" };
    case "failed":
      return { label: "Failed", tone: "error" };
  }
}

export function getIndexingStatusMeta(
  doc: Pick<DocumentDetailResponse, "is_indexed" | "status">,
): {
  label: string;
  tone: StatusTone;
} {
  if (doc.is_indexed) {
    return { label: "Indexed", tone: "success" };
  }
  if (doc.status === "failed") {
    return { label: "Not Indexed", tone: "error" };
  }
  if (doc.status === "pending" || doc.status === "processing") {
    return { label: "Awaiting Extraction", tone: "neutral" };
  }
  return { label: "Not Indexed", tone: "warning" };
}

/**
 * Client-side pre-validation aligned with backend PDFStorageService limits.
 * Returns a safe user-facing message when invalid, or `null` when valid.
 */
export function validatePdfFile(file: File): string | null {
  const trimmedName = file.name.trim();
  if (!trimmedName) {
    return "A filename is required for PDF uploads.";
  }
  if (/[\x00-\x1f\x7f]/.test(trimmedName)) {
    return "Filename contains invalid control characters.";
  }
  if (trimmedName.length > MAX_FILENAME_LENGTH) {
    return `Filename exceeds the maximum length of ${MAX_FILENAME_LENGTH} characters.`;
  }
  if (
    trimmedName.includes("/") ||
    trimmedName.includes("\\") ||
    trimmedName.includes("..")
  ) {
    return "Filename must not contain path separators or traversal sequences.";
  }
  if (!trimmedName.toLowerCase().endsWith(".pdf")) {
    return "Only PDF files with a .pdf extension are supported.";
  }
  const stem = trimmedName.slice(0, -4).trim();
  if (!stem || stem === "." || stem === "..") {
    return "Only PDF files with a valid filename and .pdf extension are supported.";
  }
  if (file.size === 0) {
    return "The selected PDF file is empty.";
  }
  if (file.size > API_LIMITS.maxUploadSizeBytes) {
    return `File size (${formatBytes(file.size)}) exceeds the 25 MB upload limit.`;
  }
  return null;
}
