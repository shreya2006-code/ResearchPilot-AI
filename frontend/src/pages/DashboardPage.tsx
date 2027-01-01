import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  BookOpenCheck,
  Clock,
  Database,
  FileText,
  Layers,
  RefreshCw,
  Server,
} from "lucide-react";
import { Link, useOutletContext } from "react-router-dom";
import { ApiError, isAbortError } from "../api/client";
import { listDocuments } from "../api/documents";
import { getSystemHealth } from "../api/health";
import { StatusBadge } from "../components/common/StatusBadge";
import { PdfUploadCard } from "../components/documents/PdfUploadCard";
import type { AppShellOutletContext } from "../components/layout/AppShell";
import { PageHeader } from "../components/layout/PageHeader";
import { API_LIMITS, type DocumentListResponse } from "../types/api";
import {
  formatBytes,
  formatNumber,
  formatShortDate,
  getDocumentStatusMeta,
  getIndexingStatusMeta,
} from "../utils/format";
import {
  INITIAL_HEALTH_STATE,
  UNAVAILABLE_HEALTH_STATE,
  connectionStateLabel,
  connectionStateTone,
  mapSystemHealthToView,
  type HealthViewState,
} from "../utils/health";

const RECENT_DOCUMENTS_LIMIT = 6;

export function DashboardPage() {
  const shellContext = useOutletContext<AppShellOutletContext | null>();
  const hasShellHealth = shellContext !== null;

  const [standaloneHealth, setStandaloneHealth] = useState<HealthViewState>(
    INITIAL_HEALTH_STATE,
  );
  const [isRefreshingStandaloneHealth, setIsRefreshingStandaloneHealth] =
    useState(false);
  const healthControllerRef = useRef<AbortController | null>(null);

  const [corpusData, setCorpusData] = useState<DocumentListResponse | null>(
    null,
  );
  const [isLoadingCorpus, setIsLoadingCorpus] = useState(true);
  const [corpusError, setCorpusError] = useState<string | null>(null);
  const corpusControllerRef = useRef<AbortController | null>(null);

  const fetchStandaloneHealth = useCallback(async () => {
    healthControllerRef.current?.abort();
    const controller = new AbortController();
    healthControllerRef.current = controller;

    setIsRefreshingStandaloneHealth(true);
    setStandaloneHealth(INITIAL_HEALTH_STATE);

    try {
      const snapshot = await getSystemHealth(controller.signal);
      if (!controller.signal.aborted) {
        setStandaloneHealth(mapSystemHealthToView(snapshot));
      }
    } catch (error) {
      if (isAbortError(error) || controller.signal.aborted) {
        return;
      }
      setStandaloneHealth(UNAVAILABLE_HEALTH_STATE);
    } finally {
      if (!controller.signal.aborted) {
        setIsRefreshingStandaloneHealth(false);
      }
    }
  }, []);

  const loadCorpusOverview = useCallback(async () => {
    corpusControllerRef.current?.abort();
    const controller = new AbortController();
    corpusControllerRef.current = controller;

    setIsLoadingCorpus(true);
    setCorpusError(null);

    try {
      const response = await listDocuments({
        limit: API_LIMITS.maxDocumentListLimit,
        offset: 0,
        signal: controller.signal,
      });
      if (!controller.signal.aborted) {
        setCorpusData(response);
      }
    } catch (error) {
      if (isAbortError(error) || controller.signal.aborted) {
        return;
      }
      setCorpusData(null);
      setCorpusError(
        error instanceof ApiError
          ? error.detail
          : "Unable to load corpus metrics from the API.",
      );
    } finally {
      if (!controller.signal.aborted) {
        setIsLoadingCorpus(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadCorpusOverview();
    return () => {
      corpusControllerRef.current?.abort();
    };
  }, [loadCorpusOverview]);

  useEffect(() => {
    if (hasShellHealth) {
      return;
    }
    void fetchStandaloneHealth();
    return () => {
      healthControllerRef.current?.abort();
    };
  }, [hasShellHealth, fetchStandaloneHealth]);

  const health = shellContext?.health ?? standaloneHealth;
  const isRefreshingHealth =
    shellContext?.isRefreshingHealth ?? isRefreshingStandaloneHealth;

  const handleRefreshHealth = () => {
    if (shellContext) {
      void shellContext.refreshHealth();
    } else {
      void fetchStandaloneHealth();
    }
  };

  const handleRefreshAll = () => {
    handleRefreshHealth();
    void loadCorpusOverview();
  };

  const metrics = useMemo(() => {
    if (!corpusData) {
      return null;
    }
    const items = corpusData.items;
    let indexedCount = 0;
    let pendingOrProcessingCount = 0;
    let failedCount = 0;
    let totalPages = 0;
    let docsWithPages = 0;

    for (const doc of items) {
      if (doc.is_indexed) {
        indexedCount += 1;
      }
      if (doc.status === "pending" || doc.status === "processing") {
        pendingOrProcessingCount += 1;
      } else if (doc.status === "failed") {
        failedCount += 1;
      }
      if (doc.page_count !== null) {
        totalPages += doc.page_count;
        docsWithPages += 1;
      }
    }

    return {
      totalDocuments: corpusData.total,
      loadedCount: items.length,
      isPartialSample: corpusData.total > items.length,
      indexedCount,
      pendingOrProcessingCount,
      failedCount,
      totalPages: docsWithPages > 0 ? totalPages : null,
      docsWithPages,
    };
  }, [corpusData]);

  const recentDocuments = useMemo(
    () => (corpusData ? corpusData.items.slice(0, RECENT_DOCUMENTS_LIMIT) : []),
    [corpusData],
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Dashboard"
        description="Monitor backend and database connectivity, review your indexed scientific corpus, and ingest new PDF papers."
        actions={
          <>
            <button
              type="button"
              onClick={handleRefreshAll}
              disabled={isLoadingCorpus || isRefreshingHealth}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 shadow-2xs transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${
                  isLoadingCorpus || isRefreshingHealth ? "animate-spin" : ""
                }`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>
            <Link
              to="/documents"
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white shadow-2xs transition-colors hover:bg-indigo-700"
            >
              <span>Document Library</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </>
        }
      />

      {/* System Status */}
      <section
        aria-labelledby="system-status-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2
              id="system-status-heading"
              className="text-sm font-semibold text-slate-900"
            >
              System Status
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Live connectivity from <code className="font-mono">/health</code>{" "}
              and <code className="font-mono">/health/db</code>
            </p>
          </div>
          <button
            type="button"
            onClick={handleRefreshHealth}
            disabled={isRefreshingHealth}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isRefreshingHealth ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>Refresh Status</span>
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="flex items-start justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50/70 px-4 py-3">
            <div className="flex items-start gap-2.5">
              <Server
                className="mt-0.5 h-4 w-4 shrink-0 text-slate-500"
                aria-hidden="true"
              />
              <div>
                <p className="text-xs font-semibold text-slate-800">
                  Backend API
                </p>
                <p className="mt-0.5 text-xs text-slate-600">
                  {health.apiDetail}
                </p>
              </div>
            </div>
            <StatusBadge
              label={connectionStateLabel(health.apiState)}
              tone={connectionStateTone(health.apiState)}
              pulse={health.apiState === "loading"}
            />
          </div>

          <div className="flex items-start justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50/70 px-4 py-3">
            <div className="flex items-start gap-2.5">
              <Database
                className="mt-0.5 h-4 w-4 shrink-0 text-slate-500"
                aria-hidden="true"
              />
              <div>
                <p className="text-xs font-semibold text-slate-800">
                  PostgreSQL &amp; pgvector
                </p>
                <p className="mt-0.5 text-xs text-slate-600">
                  {health.dbDetail}
                </p>
              </div>
            </div>
            <StatusBadge
              label={connectionStateLabel(health.dbState)}
              tone={connectionStateTone(health.dbState)}
              pulse={health.dbState === "loading"}
            />
          </div>
        </div>
      </section>

      {/* Research Corpus Overview */}
      <section aria-labelledby="corpus-overview-heading" className="space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2
            id="corpus-overview-heading"
            className="text-sm font-semibold text-slate-900"
          >
            Research Corpus Overview
          </h2>
          {metrics?.isPartialSample ? (
            <p className="text-xs text-slate-500">
              Status breakdown and page totals reflect the latest{" "}
              {formatNumber(metrics.loadedCount)} of{" "}
              {formatNumber(metrics.totalDocuments)} documents.
            </p>
          ) : null}
        </div>

        {corpusError ? (
          <div
            role="alert"
            className="flex flex-col gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3.5 text-sm text-rose-800 sm:flex-row sm:items-center sm:justify-between"
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle
                className="mt-0.5 h-4 w-4 shrink-0 text-rose-600"
                aria-hidden="true"
              />
              <div>
                <p className="font-medium">Unable to load corpus overview</p>
                <p className="text-xs text-rose-700">{corpusError}</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => void loadCorpusOverview()}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100/50"
            >
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Retry</span>
            </button>
          </div>
        ) : null}

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <MetricCard
            label="Total Documents"
            value={
              isLoadingCorpus && !metrics
                ? "…"
                : metrics
                  ? formatNumber(metrics.totalDocuments)
                  : "—"
            }
            sublabel="Uploaded research PDFs"
            icon={<FileText className="h-4 w-4 text-indigo-600" />}
          />
          <MetricCard
            label="Indexed"
            value={
              isLoadingCorpus && !metrics
                ? "…"
                : metrics
                  ? formatNumber(metrics.indexedCount)
                  : "—"
            }
            sublabel="Ready for hybrid search & QA"
            icon={<BookOpenCheck className="h-4 w-4 text-emerald-600" />}
          />
          <MetricCard
            label="Pending / Processing"
            value={
              isLoadingCorpus && !metrics
                ? "…"
                : metrics
                  ? formatNumber(metrics.pendingOrProcessingCount)
                  : "—"
            }
            sublabel="Awaiting extraction"
            icon={<Clock className="h-4 w-4 text-amber-600" />}
          />
          <MetricCard
            label="Failed"
            value={
              isLoadingCorpus && !metrics
                ? "…"
                : metrics
                  ? formatNumber(metrics.failedCount)
                  : "—"
            }
            sublabel="Ingestion errors"
            icon={<AlertCircle className="h-4 w-4 text-rose-600" />}
          />
          <MetricCard
            label="Total Pages"
            value={
              isLoadingCorpus && !metrics
                ? "…"
                : metrics
                  ? metrics.totalPages !== null
                    ? formatNumber(metrics.totalPages)
                    : metrics.totalDocuments === 0
                      ? "0"
                      : "—"
                  : "—"
            }
            sublabel={
              metrics && metrics.docsWithPages > 0
                ? `Across ${formatNumber(metrics.docsWithPages)} extracted PDFs`
                : "Extracted page count"
            }
            icon={<Layers className="h-4 w-4 text-slate-600" />}
          />
        </div>
      </section>

      {/* Main 2-column grid: Recent Documents + Quick Upload */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section
          aria-labelledby="recent-documents-heading"
          className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-2xs lg:col-span-7"
        >
          <div className="flex items-center justify-between gap-3 border-b border-slate-200 px-5 py-4">
            <div>
              <h2
                id="recent-documents-heading"
                className="text-sm font-semibold text-slate-900"
              >
                Recent Documents
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Latest papers ingested into your research library
              </p>
            </div>
            <Link
              to="/documents"
              className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700"
            >
              <span>View all</span>
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </Link>
          </div>

          <div className="flex-1">
            {isLoadingCorpus && !corpusData ? (
              <div className="space-y-3 p-5" aria-busy="true">
                {[0, 1, 2].map((item) => (
                  <div
                    key={item}
                    className="h-14 animate-pulse rounded-lg bg-slate-100"
                  />
                ))}
              </div>
            ) : corpusError ? (
              <div className="p-6 text-center text-sm text-slate-500">
                Recent documents are unavailable while the document API cannot
                be reached.
              </div>
            ) : recentDocuments.length === 0 ? (
              <div className="flex flex-col items-center justify-center px-6 py-12 text-center">
                <div className="flex h-11 w-11 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-slate-400">
                  <FileText className="h-5 w-5" aria-hidden="true" />
                </div>
                <p className="mt-3 text-sm font-medium text-slate-900">
                  No research papers uploaded yet
                </p>
                <p className="mt-1 max-w-sm text-xs leading-relaxed text-slate-500">
                  Upload a PDF using the quick upload panel or open the Document
                  Library to begin building your searchable literature corpus.
                </p>
              </div>
            ) : (
              <ul className="divide-y divide-slate-100">
                {recentDocuments.map((doc) => {
                  const statusMeta = getDocumentStatusMeta(doc.status);
                  const indexingMeta = getIndexingStatusMeta(doc);
                  return (
                    <li
                      key={doc.id}
                      className="flex flex-col gap-2 px-5 py-3.5 transition-colors hover:bg-slate-50/80 sm:flex-row sm:items-center sm:justify-between"
                    >
                      <div className="min-w-0">
                        <Link
                          to="/documents"
                          className="block truncate text-sm font-medium text-slate-900 hover:text-indigo-600"
                          title={doc.original_filename}
                        >
                          {doc.original_filename}
                        </Link>
                        <p className="mt-0.5 text-xs text-slate-500">
                          {formatShortDate(doc.created_at)} ·{" "}
                          {formatBytes(doc.file_size_bytes)}
                          {doc.page_count !== null
                            ? ` · ${formatNumber(doc.page_count)} pages`
                            : ""}
                        </p>
                      </div>
                      <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                        <StatusBadge
                          label={statusMeta.label}
                          tone={statusMeta.tone}
                        />
                        <StatusBadge
                          label={indexingMeta.label}
                          tone={indexingMeta.tone}
                        />
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </section>

        <div className="lg:col-span-5">
          <PdfUploadCard
            title="Quick PDF Upload"
            description="Upload a scientific paper directly from the dashboard · PDF only · Max 25 MB"
            compact
            onUploadComplete={() => void loadCorpusOverview()}
            onIndexComplete={() => void loadCorpusOverview()}
          />
        </div>
      </div>
    </div>
  );
}

interface MetricCardProps {
  label: string;
  value: string;
  sublabel: string;
  icon: React.ReactNode;
}

function MetricCard({ label, value, sublabel, icon }: MetricCardProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-600">{label}</span>
        <span aria-hidden="true">{icon}</span>
      </div>
      <p className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
        {value}
      </p>
      <p className="mt-1 text-[11px] text-slate-500">{sublabel}</p>
    </div>
  );
}
