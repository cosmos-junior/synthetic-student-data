import { act, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { MLUtilityEvaluation } from "../types";
import { MlUtilityPage } from "../pages/MlUtilityPage";

const api = vi.hoisted(() => ({
  fetchMlTargetRecommendations: vi.fn(),
  listDatasets: vi.fn(),
  listJobs: vi.fn(),
  listMlUtilityEvaluations: vi.fn(),
  runMlUtilityEvaluation: vi.fn(),
}));

vi.mock("../api", () => api);

function makeEvaluation(
  taskType: MLUtilityEvaluation["task_type"],
  overrides: Partial<MLUtilityEvaluation> = {}
): MLUtilityEvaluation {
  const taskMetrics: Pick<MLUtilityEvaluation, "trtr_metrics" | "tstr_metrics"> =
    taskType === "classification"
      ? {
          trtr_metrics: {
            accuracy: 0.9,
            accuracy_std: 0.02,
            precision: 0.85,
            recall: 0.8,
            macro_f1: 0.82,
          },
          tstr_metrics: {
            accuracy: 0.84,
            accuracy_std: 0.04,
            precision: 0.81,
            recall: 0.76,
            macro_f1: 0.78,
          },
        }
      : {
          trtr_metrics: { r2: 0.75, r2_std: 0.03, rmse: 4, mae: 3 },
          tstr_metrics: { r2: 0.68, r2_std: 0.06, rmse: 4.5, mae: 3.4 },
        };

  return {
    id: `evaluation-${taskType}`,
    experiment_group: `group-${taskType}`,
    dataset: null,
    dataset_name: "Built-in Student Dataset",
    dataset_version: 1,
    dataset_fingerprint: "sha256-fingerprint",
    preprocessing_config: { missing_strategy: "keep" },
    generation_job: "job-1",
    model_name: "Gaussian Copula",
    target_column: taskType === "classification" ? "academic_status" : "final_score",
    task_type: taskType,
    algorithm: "random_forest",
    test_size: 0.2,
    random_seed: 42,
    seeds: [42, 7],
    successful_repetitions: 2,
    ...taskMetrics,
    status: "completed",
    error_message: "",
    created_at: "2026-12-01T10:00:00Z",
    completed_at: "2026-12-01T10:00:10Z",
    ...overrides,
  };
}

function renderUtilityPage() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <MlUtilityPage token="test-token" />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("ML Utility Dashboard", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.listDatasets.mockResolvedValue([]);
    api.listJobs.mockResolvedValue([]);
    api.fetchMlTargetRecommendations.mockResolvedValue({
      dataset_id: "builtin",
      targets: [
        { column: "academic_status", task_type: "classification", unique_count: 3, dtype: "object" },
      ],
    });
    api.listMlUtilityEvaluations.mockResolvedValue([]);
  });

  it("renders classification results with the stored target, algorithm, seed summary, and directional metric gaps", async () => {
    api.listMlUtilityEvaluations.mockResolvedValue([
      makeEvaluation("classification"),
    ]);

    renderUtilityPage();

    expect(await screen.findByText("Selected evaluation summary")).toBeInTheDocument();
    expect(screen.getByText(/academic_status.*classification.*random_forest/)).toBeInTheDocument();
    expect(screen.getByText(/Requested repetitions: 2/)).toBeInTheDocument();
    expect(screen.getByText(/Seeds: 42, 7/)).toBeInTheDocument();
    expect(screen.getAllByText("Macro precision").length).toBeGreaterThan(0);
    expect(screen.queryByText("RMSE")).not.toBeInTheDocument();
    expect(screen.getByText("TSTR − TRTR")).toBeInTheDocument();
    expect(screen.getByText(/Accuracy: TSTR was better in 0, TRTR was better in 1/)).toBeInTheDocument();
    expect(screen.getByLabelText("Chart metric")).toBeInTheDocument();
  });

  it("renders regression metrics in target units without classification metrics", async () => {
    api.fetchMlTargetRecommendations.mockResolvedValue({
      dataset_id: "builtin",
      targets: [
        { column: "final_score", task_type: "regression", unique_count: 80, dtype: "float64" },
      ],
    });
    api.listMlUtilityEvaluations.mockResolvedValue([
      makeEvaluation("regression"),
    ]);

    renderUtilityPage();

    expect((await screen.findAllByText("MAE")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("RMSE").length).toBeGreaterThan(0);
    expect(screen.getAllByText("R²").length).toBeGreaterThan(0);
    expect(screen.queryByText("Macro-F1")).not.toBeInTheDocument();
    expect(screen.getByText(/target column's units/)).toBeInTheDocument();
    expect(screen.getByText(/R²: TSTR was better in 0, TRTR was better in 1/)).toBeInTheDocument();
  });

  it("shows missing metric values as N/A rather than zero", async () => {
    api.listMlUtilityEvaluations.mockResolvedValue([
      makeEvaluation("classification", {
        trtr_metrics: { accuracy: 0.8 },
        tstr_metrics: {},
      }),
    ]);

    renderUtilityPage();

    expect(await screen.findByText("TRTR or TSTR result is unavailable.")).toBeInTheDocument();
    expect(screen.getAllByText("N/A").length).toBeGreaterThan(0);
    expect(screen.queryByText("0.0000")).not.toBeInTheDocument();
  });

  it("reports partial repeated-seed completion and the persisted standard deviations", async () => {
    api.listMlUtilityEvaluations.mockResolvedValue([
      makeEvaluation("classification", {
        seeds: [42, 7, 101],
        successful_repetitions: 2,
      }),
    ]);

    renderUtilityPage();

    expect(
      await screen.findByText("Status: Completed with incomplete repetitions")
    ).toBeInTheDocument();
    expect(screen.getByText(/2\/3 \(random_forest\)/)).toBeInTheDocument();
    expect(screen.getByText(/0.9000 ± 0.0200/)).toBeInTheDocument();
    expect(screen.getByText(/standard deviation describes observed variability/)).toBeInTheDocument();
  });

  it("shows an empty state when no evaluation has been saved", async () => {
    renderUtilityPage();

    expect(await screen.findByText(/No evaluation exists for this dataset yet/)).toBeInTheDocument();
  });

  it("shows a loading state while saved evaluations are being retrieved", async () => {
    let resolveEvaluations: ((evaluations: MLUtilityEvaluation[]) => void) | undefined;
    api.listMlUtilityEvaluations.mockReturnValue(
      new Promise<MLUtilityEvaluation[]>((resolve) => {
        resolveEvaluations = resolve;
      })
    );

    renderUtilityPage();

    expect(await screen.findByText(/Loading ML utility evaluations/)).toBeInTheDocument();
    await act(async () => resolveEvaluations?.([]));
  });

  it("shows an error state when saved evaluations cannot be retrieved", async () => {
    api.listMlUtilityEvaluations.mockRejectedValue(new Error("Service unavailable"));

    renderUtilityPage();

    expect(
      await screen.findByText(/Saved ML utility evaluations could not be loaded: Service unavailable/)
    ).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText(/Evaluation results are unavailable/)).toBeInTheDocument();
    });
  });
});
