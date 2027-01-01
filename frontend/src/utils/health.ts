import type { SystemHealthSnapshot } from "../api/health";
import type { StatusTone } from "../components/common/StatusBadge";

export type ConnectionState = "loading" | "connected" | "unavailable";

export interface HealthViewState {
  apiState: ConnectionState;
  apiDetail: string;
  dbState: ConnectionState;
  dbDetail: string;
}

export const INITIAL_HEALTH_STATE: HealthViewState = {
  apiState: "loading",
  apiDetail: "Checking backend API health…",
  dbState: "loading",
  dbDetail: "Checking PostgreSQL connectivity…",
};

export const REFRESHING_HEALTH_STATE: HealthViewState = {
  apiState: "loading",
  apiDetail: "Refreshing backend API health…",
  dbState: "loading",
  dbDetail: "Refreshing PostgreSQL connectivity…",
};

export const UNAVAILABLE_HEALTH_STATE: HealthViewState = {
  apiState: "unavailable",
  apiDetail: "Backend API is unavailable.",
  dbState: "unavailable",
  dbDetail: "PostgreSQL database is unavailable.",
};

export function mapSystemHealthToView(
  snapshot: SystemHealthSnapshot,
): HealthViewState {
  const apiConnected = snapshot.api?.status === "ok";
  const dbConnected =
    snapshot.database?.status === "ok" &&
    snapshot.database.database === "connected";

  return {
    apiState: apiConnected ? "connected" : "unavailable",
    apiDetail: apiConnected
      ? `${snapshot.api?.service} v${snapshot.api?.version}`
      : (snapshot.apiError ?? "Backend API is unavailable."),
    dbState: dbConnected ? "connected" : "unavailable",
    dbDetail: dbConnected
      ? "PostgreSQL connected"
      : (snapshot.databaseError ?? "PostgreSQL database is unavailable."),
  };
}

export function connectionStateTone(state: ConnectionState): StatusTone {
  if (state === "connected") return "success";
  if (state === "unavailable") return "error";
  return "neutral";
}

export function connectionStateLabel(
  state: ConnectionState,
  prefix?: string,
): string {
  const statusText =
    state === "connected"
      ? "Connected"
      : state === "unavailable"
        ? "Unavailable"
        : "Checking…";
  return prefix ? `${prefix}: ${statusText}` : statusText;
}
