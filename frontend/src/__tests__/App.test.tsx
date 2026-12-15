import "@testing-library/jest-dom/vitest";
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, beforeEach, vi } from "vitest";
import App from "../App";
import { EvaluationPage } from "../pages/EvaluationPage";
import { LoginPage } from "../pages/LoginPage";
import { MlUtilityPage } from "../pages/MlUtilityPage";
import { PrivacyPage } from "../pages/PrivacyPage";
import { RegisterPage } from "../pages/RegisterPage";
import { AUTH_EXPIRED_EVENT } from "../api";

function renderWithQuery(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("Authentication & Protected Routing", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("redirects unauthenticated users to the login page", () => {
    renderWithQuery(<App />);
    expect(screen.getByText(/Sign in to SynthLab/i)).toBeInTheDocument();
  });

  it("uses the HttpOnly-cookie session without persisting an auth token", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      if (String(input).includes("/auth/csrf/")) {
        return Promise.resolve(new Response(JSON.stringify({ csrf_token: "test-csrf" }), { status: 200 }));
      }
      if (String(input).includes("/auth/login/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              expires_at: new Date(Date.now() + 7 * 24 * 60 * 60_000).toISOString(),
              user: {
                id: 1,
                username: "researcher",
                email: "researcher@example.com",
                full_name: "Researcher",
                is_staff: false,
                date_joined: "2025-01-01T00:00:00Z",
              },
            }),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("[]", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithQuery(<App />);
    fireEvent.change(screen.getByLabelText("Username or Email"), {
      target: { value: "researcher" },
    });
    fireEvent.change(screen.getByLabelText("Password"), {
      target: { value: "a-strong-password" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Sign In/i }));

    await waitFor(() => {
      expect(localStorage.getItem("auth_session")).toBe("1");
    });
    expect(localStorage.getItem("auth_token")).toBeNull();
    expect(sessionStorage.getItem("auth_token")).toBeNull();
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/auth/login/"),
      expect.objectContaining({
        credentials: "include",
        headers: expect.objectContaining({ "X-CSRFToken": "test-csrf" }),
      })
    );
  });

  it("refreshes the saved token before expiry", async () => {
    vi.useFakeTimers();
    const expiresAt = new Date(Date.now() + 61_000).toISOString();
    localStorage.setItem("auth_session", "1");
    localStorage.setItem("auth_user", "researcher");
    localStorage.setItem("auth_expires_at", expiresAt);
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      if (String(input).includes("/auth/csrf/")) {
        return Promise.resolve(new Response(JSON.stringify({ csrf_token: "test-csrf" }), { status: 200 }));
      }
      if (String(input).includes("/auth/refresh/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              expires_at: new Date(Date.now() + 7 * 24 * 60 * 60_000).toISOString(),
            }),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("[]", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    try {
      renderWithQuery(<App />);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2_000);
      });

      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/auth/refresh/"),
        expect.objectContaining({
          headers: expect.objectContaining({ "X-CSRFToken": "test-csrf" }),
          credentials: "include",
        })
      );
      expect(localStorage.getItem("auth_token")).toBeNull();
      expect(localStorage.getItem("auth_session")).toBe("1");
    } finally {
      vi.useRealTimers();
    }
  });

  it("clears stored credentials and returns to login after an expired-session event", async () => {
    localStorage.setItem("auth_session", "1");
    localStorage.setItem("auth_user", "researcher");
    localStorage.setItem("auth_expires_at", new Date(Date.now() + 5 * 60_000).toISOString());
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(new Response("[]", { status: 200 })))
    );

    renderWithQuery(<App />);
    act(() => window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT)));

    await waitFor(() => {
      expect(screen.getByText(/Sign in to SynthLab/i)).toBeInTheDocument();
    });
    expect(localStorage.getItem("auth_session")).toBeNull();
    expect(localStorage.getItem("auth_expires_at")).toBeNull();
    expect(sessionStorage.getItem("auth_session")).toBeNull();
  });

  it("toggles password visibility and validates empty login form", async () => {
    const onAuth = vi.fn();
    renderWithQuery(
      <MemoryRouter>
        <LoginPage onAuthenticated={onAuth} />
      </MemoryRouter>
    );

    const pwInput = screen.getByLabelText("Password") as HTMLInputElement;
    expect(pwInput.type).toBe("password");

    fireEvent.click(screen.getByLabelText("Show Password"));
    expect(pwInput.type).toBe("text");

    fireEvent.click(screen.getByRole("button", { name: /Sign In/i }));
    await waitFor(() => {
      expect(screen.getByText(/Username or email is required/i)).toBeInTheDocument();
    });
    expect(onAuth).not.toHaveBeenCalled();
  });

  it("validates registration password match and terms acceptance", async () => {
    const onAuth = vi.fn();
    renderWithQuery(
      <MemoryRouter>
        <RegisterPage onAuthenticated={onAuth} />
      </MemoryRouter>
    );

    fireEvent.change(screen.getByLabelText("Full Name"), { target: { value: "Jane Doe" } });
    fireEvent.change(screen.getByLabelText("Username"), { target: { value: "janedoe" } });
    fireEvent.change(screen.getByLabelText("Email Address"), { target: { value: "jane@example.com" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "password1234" } });
    fireEvent.change(screen.getByLabelText("Confirm Password"), { target: { value: "different1234" } });

    fireEvent.click(screen.getByRole("button", { name: /Create Account/i }));
    await waitFor(() => {
      expect(screen.getByText(/You must accept the terms and privacy notice/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: /Create Account/i }));
    await waitFor(() => {
      expect(screen.getByText(/Passwords do not match/i)).toBeInTheDocument();
    });
  });

  it("renders ML Utility target selector and persisted TRTR vs TSTR results", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/datasets/")) {
        return Promise.resolve(
          new Response(JSON.stringify([{ id: "ds-1", name: "StudentsPerformance", row_count: 1000 }]), {
            status: 200,
          })
        );
      }
      if (url.includes("/jobs/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                id: "job-1",
                dataset: "ds-1",
                model_type_display: "Gaussian Copula",
                status: "completed",
              },
            ]),
            { status: 200 }
          )
        );
      }
      if (url.includes("/ml-utility/targets/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              dataset_id: "ds-1",
              targets: [{ column: "math score", task_type: "regression", unique_count: 80, dtype: "int64" }],
            }),
            { status: 200 }
          )
        );
      }
      if (url.includes("/ml-utility/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                id: "ev-1",
                experiment_group: "grp-1",
                dataset: "ds-1",
                dataset_name: "StudentsPerformance",
                dataset_version: 1,
                dataset_fingerprint: "abc",
                preprocessing_config: { missing_strategy: "keep" },
                generation_job: "job-1",
                model_name: "Gaussian Copula",
                target_column: "math score",
                task_type: "regression",
                algorithm: "random_forest",
                test_size: 0.2,
                random_seed: 42,
                seeds: [42, 7],
                successful_repetitions: 2,
                trtr_metrics: { r2: 0.81, r2_std: 0.02, rmse: 6.2, mae: 4.9 },
                tstr_metrics: { r2: 0.78, r2_std: 0.03, rmse: 6.8, mae: 5.3 },
                status: "completed",
                error_message: "",
                created_at: "2026-11-30T10:00:00Z",
                completed_at: "2026-11-30T10:00:05Z",
              },
              {
                id: "ev-2",
                experiment_group: "grp-2",
                dataset: "ds-1",
                dataset_name: "StudentsPerformance",
                dataset_version: 2,
                dataset_fingerprint: "def",
                preprocessing_config: { missing_strategy: "impute_median_mode" },
                generation_job: "job-2",
                model_name: "CTGAN",
                target_column: "reading score",
                task_type: "regression",
                algorithm: "random_forest",
                test_size: 0.2,
                random_seed: 42,
                seeds: [42],
                successful_repetitions: 1,
                trtr_metrics: { r2: 0.55, rmse: 8.1, mae: 6.2 },
                tstr_metrics: { r2: 0.55, rmse: 8.4, mae: 6.4 },
                status: "completed",
                error_message: "",
                created_at: "2026-11-30T09:00:00Z",
                completed_at: "2026-11-30T09:00:05Z",
              },
            ]),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("[]", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithQuery(
      <MemoryRouter>
        <MlUtilityPage token="test-token" />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/R²=0.8100 ± 0.0200/)).toBeInTheDocument();
      expect(screen.getByText(/R²=0.7800 ± 0.0300/)).toBeInTheDocument();
      expect(screen.getByText(/2\/2 \(random_forest\)/)).toBeInTheDocument();
    });
    // Ensure runs from incompatible experiment_group (grp-2) are isolated and not mixed into grp-1 table
    expect(screen.queryByText(/0.5500/)).not.toBeInTheDocument();
  });

  it("displays explicit Unavailable and Insufficient sample states on PrivacyPage without zero substitution", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/datasets/")) {
        return Promise.resolve(new Response("[]", { status: 200 }));
      }
      if (url.includes("/jobs/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                id: "job-priv-1",
                dataset: null,
                dataset_name: "Built-in",
                model_type_display: "Gaussian Copula",
                status: "completed",
                evaluation_json: {
                  privacy: {
                    privacy_risk_label: "Low empirical proximity",
                    new_row_synthesis: 1.0,
                    dcr_baseline_protection: 0.72,
                    disclosure_protection: null,
                    dcr_mean: 1.234,
                    dcr_min: 0.456,
                    n_encoded_features: 12,
                    near_duplicate_rate: 0.0,
                    mia_status: "insufficient_sample",
                    mia_roc_auc: null,
                    mia_attack_advantage: null,
                    mia_note: "Need >= 15 members and non-members",
                  },
                },
              },
            ]),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("[]", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithQuery(
      <MemoryRouter>
        <PrivacyPage token="test-token" />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("Unavailable")).toBeInTheDocument();
      expect(screen.getByText("Insufficient sample")).toBeInTheDocument();
      expect(screen.getByText(/Need >= 15 members and non-members/)).toBeInTheDocument();
      expect(screen.getByText(/1.234 \/ 0.456 \(12D\)/)).toBeInTheDocument();
    });
  });

  it("displays N/A for null fidelity metrics on EvaluationPage instead of plotting or printing zero", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/datasets/")) {
        return Promise.resolve(new Response("[]", { status: 200 }));
      }
      if (url.includes("/evaluations/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              {
                id: "job-fid-1",
                job_id: "job-fid-1",
                dataset: null,
                dataset_name: "SingleNum",
                dataset_version: 1,
                model_name: "TVAE",
                status: "completed",
                training_row_count: 100,
                num_rows: 100,
                quality_overall: 0.88,
                column_shapes: 0.91,
                column_pair_trends: null,
                data_validity: 1.0,
                data_structure: 1.0,
                wasserstein_mean: 0.042,
                correlation_mae: null,
                rare_category_preservation: 0.95,
                missing_value_similarity: 1.0,
                new_row_synthesis: 1.0,
                dcr_baseline_protection: 0.65,
                disclosure_protection: null,
                evaluated_at: "2026-12-04T10:00:00Z",
              },
            ]),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("[]", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWithQuery(
      <MemoryRouter initialEntries={["/evaluation"]}>
        <EvaluationPage token="test-token" />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getAllByText("N/A").length).toBeGreaterThanOrEqual(2);
      expect(screen.getByText("0.0420")).toBeInTheDocument();
    });
  });

  it("renders all 3 models for an uploaded dataset, switches datasets, preserves URL filter on refresh, and refreshes when jobs complete", async () => {
    const ds1Id = "ds-retail-1";
    const ds2Id = "ds-other-2";
    let jobPollCount = 0;
    let ds1CompletedCount = 3;

    const makeEval = (
      id: string,
      dataset: string,
      datasetName: string,
      modelName: string,
      quality: number | null,
      evalError: string | null = null
    ) => ({
      id,
      job_id: id,
      dataset,
      dataset_name: datasetName,
      dataset_version: 2,
      model_name: modelName,
      status: "completed",
      training_row_count: 1200,
      num_rows: 500,
      evaluation_error: evalError,
      quality_overall: quality,
      column_shapes: quality !== null ? quality + 0.01 : null,
      column_pair_trends: quality !== null ? quality - 0.02 : null,
      data_validity: quality !== null ? 1.0 : null,
      data_structure: quality !== null ? 1.0 : null,
      wasserstein_mean: quality !== null ? 0.031 : null,
      correlation_mae: quality !== null ? 0.019 : null,
      rare_category_preservation: quality !== null ? 0.92 : null,
      missing_value_similarity: quality !== null ? 1.0 : null,
      new_row_synthesis: 1.0,
      dcr_baseline_protection: 0.7,
      disclosure_protection: null,
      evaluated_at: "2026-12-04T10:00:00Z",
    });

    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/datasets/")) {
        return Promise.resolve(
          new Response(
            JSON.stringify([
              { id: ds1Id, name: "Customer transactions", row_count: 1200, metadata_version: 2 },
              { id: ds2Id, name: "Health records", row_count: 300, metadata_version: 1 },
            ]),
            { status: 200 }
          )
        );
      }
      if (url.includes("/jobs/")) {
        jobPollCount += 1;
        return Promise.resolve(
          new Response(
            JSON.stringify(
              Array.from({ length: ds1CompletedCount }, (_, idx) => ({
                id: `job-${idx + 1}`,
                dataset: ds1Id,
                status: "completed",
              }))
            ),
            { status: 200 }
          )
        );
      }
      if (url.includes(`/evaluations/?dataset=${ds1Id}`)) {
        const list = [
          makeEval("job-1", ds1Id, "Customer transactions", "Gaussian Copula", 0.8712),
          makeEval("job-2", ds1Id, "Customer transactions", "CTGAN", 0.7435),
          makeEval("job-3", ds1Id, "Customer transactions", "TVAE", null, "Prior datetime parse error"),
        ];
        if (ds1CompletedCount >= 4) {
          list.push(makeEval("job-4", ds1Id, "Customer transactions", "TVAE (Retry)", 0.8123));
        }
        return Promise.resolve(new Response(JSON.stringify(list), { status: 200 }));
      }
      if (url.includes(`/evaluations/?dataset=${ds2Id}`)) {
        return Promise.resolve(
          new Response(
            JSON.stringify([makeEval("job-other", ds2Id, "Health records", "Gaussian Copula", 0.915)]),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("[]", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    // 1. Navigating to /evaluation?dataset=ds-retail-1 renders all 3 models (including job with missing metrics as N/A)
    const firstMount = renderWithQuery(
      <MemoryRouter initialEntries={[`/evaluation?dataset=${ds1Id}`]}>
        <EvaluationPage token="test-token" />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/Gaussian Copula/)).toBeInTheDocument();
      expect(screen.getByText("0.8712")).toBeInTheDocument();
      expect(screen.getByText("0.7435")).toBeInTheDocument();
      expect(screen.getAllByText(/TVAE/).length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText(/Prior datetime parse error/)).toBeInTheDocument();
      expect(screen.getAllByText("N/A").length).toBeGreaterThanOrEqual(1);
    });

    // 2. Selecting another dataset fetches only ds-other-2's experiment
    fireEvent.change(screen.getByLabelText("Select Dataset"), { target: { value: ds2Id } });
    await waitFor(() => {
      expect(screen.getByText("0.9150")).toBeInTheDocument();
      expect(screen.queryByText("0.8712")).not.toBeInTheDocument();
    });

    // 3. Simulate browser page refresh with persisted URL dataset param & updated completed jobs
    firstMount.unmount();
    ds1CompletedCount = 4;
    renderWithQuery(
      <MemoryRouter initialEntries={[`/evaluation?dataset=${ds1Id}`]}>
        <EvaluationPage token="test-token" />
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText("0.8712")).toBeInTheDocument();
      expect(screen.getByText("0.8123")).toBeInTheDocument();
      expect(jobPollCount).toBeGreaterThanOrEqual(2);
    });
  });
});
