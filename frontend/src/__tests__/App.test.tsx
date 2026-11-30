import "@testing-library/jest-dom/vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, beforeEach, vi } from "vitest";
import App from "../App";
import { LoginPage } from "../pages/LoginPage";
import { MlUtilityPage } from "../pages/MlUtilityPage";
import { RegisterPage } from "../pages/RegisterPage";

function renderWithQuery(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("Authentication & Protected Routing", () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it("redirects unauthenticated users to the login page", () => {
    renderWithQuery(<App />);
    expect(screen.getByText(/Sign in to SynthLab/i)).toBeInTheDocument();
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
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "password123" } });
    fireEvent.change(screen.getByLabelText("Confirm Password"), { target: { value: "different123" } });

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
                dataset: "ds-1",
                dataset_name: "StudentsPerformance",
                dataset_version: 1,
                generation_job: "job-1",
                model_name: "Gaussian Copula",
                target_column: "math score",
                task_type: "regression",
                algorithm: "random_forest",
                test_size: 0.2,
                random_seed: 42,
                trtr_metrics: { r2: 0.81, rmse: 6.2, mae: 4.9 },
                tstr_metrics: { r2: 0.78, rmse: 6.8, mae: 5.3 },
                status: "completed",
                error_message: "",
                created_at: "2026-11-30T10:00:00Z",
                completed_at: "2026-11-30T10:00:05Z",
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
      expect(screen.getByText(/R²=0.81/)).toBeInTheDocument();
      expect(screen.getByText(/R²=0.78/)).toBeInTheDocument();
    });
  });
});
