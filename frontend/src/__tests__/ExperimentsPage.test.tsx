import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { GenerationJob, MLUtilityEvaluation } from "../types";
import { ExperimentsPage } from "../pages/ExperimentsPage";

const api = vi.hoisted(() => ({
  cancelJob: vi.fn(),
  deleteJob: vi.fn(),
  listJobs: vi.fn(),
  listMlUtilityEvaluations: vi.fn(),
  rerunJob: vi.fn(),
}));

vi.mock("../api", () => api);

function makeJob(
  id: string,
  status: GenerationJob["status"] = "completed",
  overrides: Partial<GenerationJob> = {}
): GenerationJob {
  return {
    id,
    dataset: "dataset-1",
    dataset_name: "Dataset",
    dataset_fingerprint: "sha256-a",
    metadata_version: 2,
    preprocessing_decisions: { missing_strategy: "keep" },
    preprocessing_config_snapshot: { excluded_columns: [] },
    privacy_config_snapshot: {
      direct_identifier_columns: ["record_id"],
      quasi_identifier_columns: ["region"],
      sensitive_attribute_columns: ["condition"],
      excluded_columns: [],
    },
    column_overrides_snapshot: {},
    model_type: id === "job-two" ? "ctgan" : "gaussian_copula",
    model_type_display: id === "job-two" ? "CTGAN" : "Gaussian Copula",
    num_rows: 500,
    epochs: 300,
    batch_size: 500,
    random_seed: 42,
    training_row_count: 1000,
    sdv_version: "1.0",
    model_config: {},
    status,
    output_file: "",
    validation_passed: true,
    validation_errors: [],
    summary_stats: { num_records: 500 },
    evaluation_json: {
      fidelity: {
        quality_overall: id === "job-two" ? null : 0.82,
        column_shapes: 0.8,
        column_pair_trends: 0.7,
        data_validity: 0.99,
        wasserstein_mean: 0.08,
        correlation_mae: null,
        rare_category_preservation: 0.6,
        missing_value_similarity: 0.9,
      },
      privacy: {
        dcr_baseline_protection: 0.65,
        disclosure_protection: null,
        exact_duplicate_rate: 0,
        near_duplicate_rate: 0.01,
        membership_inference_risk: null,
        privacy_risk_label: "Low empirical proximity",
        disclosure_protection_columns: {
          quasi_identifiers: ["region"],
          sensitive_attributes: ["condition"],
        },
        is_formal_differential_privacy: false,
        quasi_identifiers_used: ["region"],
        sensitive_columns_used: ["condition"],
      },
    },
    error_message: "",
    duration_seconds: 12,
    fidelity_eval_version: "2.0",
    privacy_eval_version: "2.0",
    created_by_username: "researcher",
    created_at: "",
    started_at: "",
    completed_at: "",
    ...overrides,
  };
}

function makeUtility(
  id: string,
  overrides: Partial<MLUtilityEvaluation> = {}
): MLUtilityEvaluation {
  return {
    id: `utility-${id}`,
    experiment_group: "group-1",
    dataset: "dataset-1",
    dataset_name: "Dataset",
    dataset_version: 2,
    dataset_fingerprint: "sha256-a",
    preprocessing_config: { missing_strategy: "keep" },
    generation_job: id,
    model_name: id === "job-two" ? "CTGAN" : "Gaussian Copula",
    target_column: "passed",
    task_type: "classification",
    algorithm: "random_forest",
    test_size: 0.2,
    random_seed: 42,
    seeds: [42, 7],
    successful_repetitions: 2,
    trtr_metrics: { accuracy: 0.9, macro_f1: 0.88, accuracy_std: 0.01 },
    tstr_metrics: { accuracy: id === "job-two" ? 0.75 : 0.8, macro_f1: 0.7 },
    status: "completed",
    error_message: "",
    created_at: "",
    completed_at: "",
    ...overrides,
  };
}

function renderExperiments() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter>
        <ExperimentsPage token="test-token" />
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Experiment detailed comparison", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    api.listJobs.mockResolvedValue([
      makeJob("job-one"),
      makeJob("job-two"),
      makeJob("job-pending", "pending"),
      makeJob("job-failed", "failed"),
      makeJob("job-cancelled", "cancelled"),
    ]);
    api.listMlUtilityEvaluations.mockResolvedValue([
      makeUtility("job-one"),
      makeUtility("job-two"),
    ]);
  });

  it("shows an empty state and keeps non-completed experiments out of selection", async () => {
    renderExperiments();

    expect(await screen.findByText(/Select at least two completed experiments/)).toBeInTheDocument();
    expect(
      await screen.findByLabelText(/Select experiment Gaussian Copula job-pend/)
    ).toBeDisabled();
    expect(screen.getByLabelText(/Select experiment Gaussian Copula job-fail/)).toBeDisabled();
    expect(screen.getByLabelText(/Select experiment Gaussian Copula job-can/)).toBeDisabled();
    expect(api.listMlUtilityEvaluations).not.toHaveBeenCalled();
  });

  it("compares compatible completed experiments, reports missing metrics, and supports removal", async () => {
    renderExperiments();

    fireEvent.click(await screen.findByLabelText(/Select experiment Gaussian Copula job-one/));
    fireEvent.click(screen.getByLabelText(/Select experiment CTGAN job-two/));

    expect(await screen.findByText(/Same dataset, row counts, preprocessing, and privacy basis/)).toBeInTheDocument();
    expect(screen.getByText(/Correlation MAE: no values available/)).toBeInTheDocument();
    expect(screen.getAllByText("N/A").length).toBeGreaterThan(0);
    expect(screen.getByText(/not formal differential privacy guarantees/)).toBeInTheDocument();
    expect(await screen.findByText(/\(classification\)/)).toBeInTheDocument();
    expect(await screen.findByText(/Accuracy: 0.8000/)).toBeInTheDocument();
    expect(api.listMlUtilityEvaluations).toHaveBeenCalledTimes(1);

    fireEvent.click(
      screen.getByRole("button", {
        name: "Remove CTGAN (job-two) from comparison",
      })
    );
    await waitFor(() => {
      expect(screen.getByText(/Select one more completed experiment/)).toBeInTheDocument();
    });
  });

  it("warns when selected experiments use different dataset versions or fingerprints", async () => {
    api.listJobs.mockResolvedValue([
      makeJob("job-one"),
      makeJob("job-two", "completed", {
        dataset_fingerprint: "sha256-other",
        metadata_version: 3,
      }),
    ]);

    renderExperiments();
    fireEvent.click(await screen.findByLabelText(/Select experiment Gaussian Copula job-one/));
    fireEvent.click(screen.getByLabelText(/Select experiment CTGAN job-two/));

    expect(
      await screen.findByText(/not directly comparable as a controlled comparison/)
    ).toBeInTheDocument();
    expect(screen.getByText(/Dataset fingerprint differs/)).toBeInTheDocument();
    expect(screen.getByText(/Dataset version differs/)).toBeInTheDocument();
  });
});
