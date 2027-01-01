// @vitest-environment node
import { describe, expect, it } from "vitest";
import { resolveProxyTarget } from "../vite.config";

describe("Vite dev proxy target validation", () => {
  it("defaults to http://127.0.0.1:8000 when unset or blank", () => {
    expect(resolveProxyTarget(undefined)).toBe("http://127.0.0.1:8000");
    expect(resolveProxyTarget("")).toBe("http://127.0.0.1:8000");
    expect(resolveProxyTarget("   ")).toBe("http://127.0.0.1:8000");
  });

  it("accepts valid http and https proxy targets and strips trailing slashes", () => {
    expect(resolveProxyTarget("http://127.0.0.1:8000/")).toBe(
      "http://127.0.0.1:8000",
    );
    expect(resolveProxyTarget("https://backend.example.org:8443/api/")).toBe(
      "https://backend.example.org:8443/api",
    );
  });

  it("rejects unsupported schemes and malformed proxy targets with clear errors", () => {
    expect(() => resolveProxyTarget("ftp://127.0.0.1:8000")).toThrow(
      /only http:\/\/ and https:\/\/ protocols are supported/i,
    );
    expect(() => resolveProxyTarget("javascript:alert(1)")).toThrow(
      /only http:\/\/ and https:\/\/ protocols are supported/i,
    );
    expect(() => resolveProxyTarget("file:///etc/passwd")).toThrow(
      /only http:\/\/ and https:\/\/ protocols are supported/i,
    );
    expect(() => resolveProxyTarget("not-a-valid-url")).toThrow(
      /must be a valid http:\/\/ or https:\/\/ URL/i,
    );
  });
});
