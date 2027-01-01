import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../App";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("App shell and navigation", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders navigation, displays live connected health badges, and navigates between routes", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (input === "/health") {
        return jsonResponse({
          status: "ok",
          service: "ResearchPilot AI",
          version: "0.1.0",
        });
      }
      if (input === "/health/db") {
        return jsonResponse({ status: "ok", database: "connected" });
      }
      if (String(input).startsWith("/api/v1/documents")) {
        return jsonResponse({ items: [], total: 0, limit: 20, offset: 0 });
      }
      throw new Error(`Unexpected URL: ${String(input)}`);
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    expect(
      screen.getByRole("heading", { name: "Research Dashboard" }),
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText("API: Connected")).toBeInTheDocument();
      expect(screen.getByText("DB: Connected")).toBeInTheDocument();
    });

    const nav = within(
      screen.getByRole("navigation", { name: "Primary navigation" }),
    );

    await user.click(nav.getByRole("link", { name: "Document Library" }));
    expect(
      screen.getByRole("heading", { name: "Document Library" }),
    ).toBeInTheDocument();

    await user.click(nav.getByRole("link", { name: "Research Chat" }));
    expect(
      screen.getByRole("heading", { name: "Research Chat" }),
    ).toBeInTheDocument();

    await user.click(nav.getByRole("link", { name: "Paper Comparison" }));
    expect(
      screen.getByRole("heading", { name: "Paper Comparison" }),
    ).toBeInTheDocument();

    await user.click(nav.getByRole("link", { name: "Evaluation" }));
    expect(
      screen.getByRole("heading", { name: "Evaluation" }),
    ).toBeInTheDocument();
  });

  it("displays unavailable health states accurately when backend health checks fail", async () => {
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
        if (String(input).startsWith("/api/v1/documents")) {
          return jsonResponse({ items: [], total: 0, limit: 100, offset: 0 });
        }
        throw new Error(`Unexpected URL: ${String(input)}`);
    });

    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("API: Connected")).toBeInTheDocument();
      expect(screen.getByText("DB: Unavailable")).toBeInTheDocument();
    });
  });

  it("supports manual health refresh and recovers from unavailable network state", async () => {
    let healthy = false;
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        if (!healthy) {
          throw new TypeError("Failed to fetch");
        }
        if (input === "/health") {
          return jsonResponse({
            status: "ok",
            service: "ResearchPilot AI",
            version: "0.1.0",
          });
        }
        if (input === "/health/db") {
          return jsonResponse({ status: "ok", database: "connected" });
        }
        if (String(input).startsWith("/api/v1/documents")) {
          return jsonResponse({ items: [], total: 0, limit: 100, offset: 0 });
        }
        throw new Error(`Unexpected URL: ${String(input)}`);
      });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    await waitFor(() => {
      expect(screen.getByText("API: Unavailable")).toBeInTheDocument();
      expect(screen.getByText("DB: Unavailable")).toBeInTheDocument();
    });

    healthy = true;
    await user.click(
      screen.getByRole("button", { name: "Refresh system health" }),
    );

    await waitFor(() => {
      expect(screen.getByText("API: Connected")).toBeInTheDocument();
      expect(screen.getByText("DB: Connected")).toBeInTheDocument();
    });

    const healthCalls = fetchMock.mock.calls.filter(
      ([url]) => url === "/health" || url === "/health/db",
    );
    // 2 calls on mount (/health + /health/db) + 2 calls on manual refresh
    expect(healthCalls).toHaveLength(4);
  });
});
