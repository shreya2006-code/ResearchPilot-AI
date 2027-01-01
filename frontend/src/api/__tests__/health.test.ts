import { afterEach, describe, expect, it, vi } from "vitest";
import { getDatabaseHealth, getHealth, getSystemHealth } from "../health";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("health API service", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("returns connected API and PostgreSQL health on 200 responses", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (input === "/health") {
        return jsonResponse({
          status: "ok",
          service: "ResearchPilot AI",
          version: "0.1.0",
        });
      }
      if (input === "/health/db") {
        return jsonResponse({
          status: "ok",
          database: "connected",
        });
      }
      throw new Error(`Unexpected URL: ${String(input)}`);
    });

    const health = await getHealth();
    const db = await getDatabaseHealth();
    expect(health).toEqual({
      status: "ok",
      service: "ResearchPilot AI",
      version: "0.1.0",
    });
    expect(db).toEqual({ status: "ok", database: "connected" });

    const snapshot = await getSystemHealth();
    expect(snapshot.api?.status).toBe("ok");
    expect(snapshot.apiError).toBeNull();
    expect(snapshot.database?.database).toBe("connected");
    expect(snapshot.databaseError).toBeNull();
  });

  it("parses structured HTTP 503 database unavailability without failing API health", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (input === "/health") {
        return jsonResponse({
          status: "ok",
          service: "ResearchPilot AI",
          version: "0.1.0",
        });
      }
      if (input === "/health/db") {
        return jsonResponse(
          {
            status: "error",
            database: "unavailable",
            detail: "Database connection failed.",
          },
          503,
        );
      }
      throw new Error(`Unexpected URL: ${String(input)}`);
    });

    const snapshot = await getSystemHealth();
    expect(snapshot.api?.status).toBe("ok");
    expect(snapshot.apiError).toBeNull();
    expect(snapshot.database).toEqual({
      status: "error",
      database: "unavailable",
      detail: "Database connection failed.",
    });
    expect(snapshot.databaseError).toBe("Database connection failed.");
  });

  it("reports both services unavailable when backend is unreachable", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(
      new TypeError("Failed to fetch"),
    );

    const snapshot = await getSystemHealth();
    expect(snapshot.api).toBeNull();
    expect(snapshot.apiError).toBe(
      "Unable to connect to the ResearchPilot API server.",
    );
    expect(snapshot.database).toBeNull();
    expect(snapshot.databaseError).toBe(
      "Unable to connect to the ResearchPilot API server.",
    );
  });

  it("propagates AbortError even when the sibling health call fails with a non-abort error", async () => {
    const abortErr = new DOMException("Aborted", "AbortError");

    // Case 1: /health rejects with network error, /health/db rejects with AbortError
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (input === "/health") {
        throw new TypeError("Failed to fetch");
      }
      if (input === "/health/db") {
        throw abortErr;
      }
      throw new Error(`Unexpected URL: ${String(input)}`);
    });

    await expect(getSystemHealth()).rejects.toBe(abortErr);

    // Case 2: /health rejects with AbortError, /health/db rejects with 500
    vi.restoreAllMocks();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (input === "/health") {
        throw abortErr;
      }
      if (input === "/health/db") {
        return new Response("<html>Internal server error</html>", {
          status: 500,
          headers: { "Content-Type": "text/html" },
        });
      }
      throw new Error(`Unexpected URL: ${String(input)}`);
    });

    await expect(getSystemHealth()).rejects.toBe(abortErr);
  });

  it("sanitizes non-JSON HTTP 500 responses from /health/db", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response("<html>Traceback: postgresql://secret@db/prod</html>", {
        status: 500,
        headers: { "Content-Type": "text/html" },
      }),
    );

    let caught: unknown;
    try {
      await getDatabaseHealth();
    } catch (error) {
      caught = error;
    }

    expect(caught).toBeInstanceOf(Error);
    expect((caught as { status?: number }).status).toBe(500);
    expect((caught as Error).message).not.toContain("Traceback");
    expect((caught as Error).message).not.toContain("secret");
  });

  it("never reports database as connected when HTTP status is non-2xx", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({ status: "ok", database: "connected" }, 503),
    );

    await expect(getDatabaseHealth()).rejects.toMatchObject({
      status: 503,
      errorCode: "server_error",
    });

    vi.restoreAllMocks();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (input === "/health") {
        return jsonResponse({
          status: "ok",
          service: "ResearchPilot AI",
          version: "0.1.0",
        });
      }
      if (input === "/health/db") {
        return jsonResponse({ status: "ok", database: "connected" }, 500);
      }
      throw new Error(`Unexpected URL: ${String(input)}`);
    });

    const snapshot = await getSystemHealth();
    expect(snapshot.api?.status).toBe("ok");
    expect(snapshot.database).toBeNull();
    expect(snapshot.databaseError).toBe("Database health check failed.");
  });
});
