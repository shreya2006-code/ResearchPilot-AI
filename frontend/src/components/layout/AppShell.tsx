import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  BookOpen,
  FileText,
  GitCompareArrows,
  LayoutDashboard,
  Menu,
  MessageSquareText,
  RefreshCw,
  X,
} from "lucide-react";
import { NavLink, Outlet } from "react-router-dom";
import { isAbortError } from "../../api/client";
import { getSystemHealth } from "../../api/health";
import {
  INITIAL_HEALTH_STATE,
  REFRESHING_HEALTH_STATE,
  UNAVAILABLE_HEALTH_STATE,
  connectionStateLabel,
  connectionStateTone,
  mapSystemHealthToView,
  type ConnectionState,
  type HealthViewState,
} from "../../utils/health";
import { StatusBadge } from "../common/StatusBadge";

export type { ConnectionState, HealthViewState };

interface NavItem {
  to: string;
  label: string;
  icon: typeof LayoutDashboard;
  end?: boolean;
}

const NAV_ITEMS: readonly NavItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/documents", label: "Document Library", icon: FileText },
  { to: "/chat", label: "Research Chat", icon: MessageSquareText },
  { to: "/compare", label: "Paper Comparison", icon: GitCompareArrows },
  { to: "/evaluation", label: "Evaluation", icon: Activity },
];

export interface AppShellOutletContext {
  health: HealthViewState;
  isRefreshingHealth: boolean;
  refreshHealth: () => Promise<void>;
}

export function AppShell() {
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [health, setHealth] = useState<HealthViewState>(INITIAL_HEALTH_STATE);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const activeControllerRef = useRef<AbortController | null>(null);

  const checkHealth = useCallback(async () => {
    activeControllerRef.current?.abort();
    const controller = new AbortController();
    activeControllerRef.current = controller;

    setIsRefreshing(true);
    setHealth((prev) =>
      prev.apiState === "loading" && prev.dbState === "loading"
        ? prev
        : REFRESHING_HEALTH_STATE,
    );

    try {
      const snapshot = await getSystemHealth(controller.signal);
      if (!controller.signal.aborted) {
        setHealth(mapSystemHealthToView(snapshot));
      }
    } catch (error) {
      if (isAbortError(error) || controller.signal.aborted) {
        return;
      }
      setHealth(UNAVAILABLE_HEALTH_STATE);
    } finally {
      if (!controller.signal.aborted) {
        setIsRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    void checkHealth();
    return () => {
      activeControllerRef.current?.abort();
    };
  }, [checkHealth]);

  const renderNavLinks = (onNavigate?: () => void) => (
    <nav aria-label="Primary navigation" className="flex-1 space-y-1 px-3 py-4">
      {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          onClick={onNavigate}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition-colors ${
              isActive
                ? "bg-indigo-50 font-medium text-indigo-700 ring-1 ring-inset ring-indigo-200/70"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            }`
          }
        >
          <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{label}</span>
        </NavLink>
      ))}
    </nav>
  );

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Desktop persistent left sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-200 bg-white lg:flex">
        <div className="flex h-14 items-center gap-2.5 border-b border-slate-200 px-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-xs">
            <BookOpen className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0 leading-tight">
            <div className="truncate text-sm font-semibold tracking-tight text-slate-900">
              ResearchPilot AI
            </div>
            <div className="truncate text-[11px] text-slate-500">
              Literature Intelligence
            </div>
          </div>
        </div>

        {renderNavLinks()}

        <div className="border-t border-slate-200 px-4 py-3 text-xs text-slate-500">
          <p className="font-medium text-slate-700">Grounded RAG Workspace</p>
          <p className="mt-0.5 text-[11px] text-slate-500">
            Page-level citations &amp; hybrid retrieval
          </p>
        </div>
      </aside>

      {/* Mobile slide-over navigation */}
      {mobileNavOpen ? (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative z-50 flex w-64 max-w-[80vw] flex-col bg-white shadow-xl">
            <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
                  <BookOpen className="h-4 w-4" aria-hidden="true" />
                </div>
                <span className="text-sm font-semibold text-slate-900">
                  ResearchPilot AI
                </span>
              </div>
              <button
                type="button"
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="rounded-md p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            {renderNavLinks(() => setMobileNavOpen(false))}
          </aside>
        </div>
      ) : null}

      {/* Main workspace column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-slate-200 bg-white/95 px-4 backdrop-blur-xs sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 hover:text-slate-900 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-medium text-slate-700 lg:hidden">
              ResearchPilot AI
            </span>
            <span className="hidden text-xs font-medium tracking-wide text-slate-500 uppercase lg:inline">
              Scientific Literature Workspace
            </span>
          </div>

          <div
            className="flex items-center gap-2"
            aria-label="System health status"
          >
            <StatusBadge
              label={connectionStateLabel(health.apiState, "API")}
              tone={connectionStateTone(health.apiState)}
              pulse={health.apiState === "loading"}
              title={health.apiDetail}
            />
            <StatusBadge
              label={connectionStateLabel(health.dbState, "DB")}
              tone={connectionStateTone(health.dbState)}
              pulse={health.dbState === "loading"}
              title={health.dbDetail}
            />
            <button
              type="button"
              onClick={() => void checkHealth()}
              disabled={isRefreshing}
              title="Refresh backend and database health"
              aria-label="Refresh system health"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-slate-200 bg-white text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`}
                aria-hidden="true"
              />
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Outlet
            context={
              {
                health,
                isRefreshingHealth: isRefreshing,
                refreshHealth: checkHealth,
              } satisfies AppShellOutletContext
            }
          />
        </main>
      </div>
    </div>
  );
}
