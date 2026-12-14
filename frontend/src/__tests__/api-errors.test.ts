import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, fetchDashboardSummary } from "../api";

describe("safe API error handling", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("does not expose an HTML Django traceback", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      new Response(
        "<html><body>OperationalError: secret database table and traceback</body></html>",
        { status: 500, headers: { "Content-Type": "text/html" } }
      )
    ));

    await expect(fetchDashboardSummary("token")).rejects.toMatchObject({
      name: "ApiError",
      status: 500,
      message: "Something went wrong on our server. Please try again later.",
    });
  });

  it("preserves useful validation details from JSON API responses", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: "The dataset name is required." }), {
        status: 400,
        headers: { "Content-Type": "application/json" },
      })
    ));

    await expect(fetchDashboardSummary("token")).rejects.toMatchObject({
      name: "ApiError",
      status: 400,
      message: "The dataset name is required.",
    });
  });

  it("returns a safe message when the API cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));

    await expect(fetchDashboardSummary("token")).rejects.toBeInstanceOf(ApiError);
    await expect(fetchDashboardSummary("token")).rejects.toMatchObject({
      status: 0,
      code: "NETWORK_ERROR",
      message: "Unable to connect to SynthLab. Check your internet or server connection and try again.",
    });
  });
});
