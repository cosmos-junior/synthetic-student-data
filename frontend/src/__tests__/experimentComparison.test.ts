import { describe, expect, it } from "vitest";
import type { GenerationJob, MLUtilityEvaluation } from "../types";
import {
  assessExperimentCompatibility,
  assessUtilityGroupCompatibility,
  FIDELITY_QUALITY_METRICS,
  getUtilityMetrics,
  numericMetric,
  PRIVACY_METRICS,
  rankMetricValues,
} from "../utils/experimentComparison";

function makeJob(id: string, overrides: Partial<GenerationJob> = {}): GenerationJob {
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
    model_type: "gaussian_copula",
    model_type_display: "Gaussian Copula",
    num_rows: 500,
    epochs: 300,
    batch_size: 500,
    random_seed: 42,
    training_row_count: 1000,
    sdv_version: "1.0",
    model_config: {},
    status: "completed",
    output_file: "",
    validation_passed: true,
    validation_errors: [],
    summary_stats: { num_records: 500 },
    evaluation_json: {
      fidelity: { quality_overall: 0.8 },
      privacy: { privacy_risk_label: "Low empirical proximity" },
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
    id,
    experiment_group: "group-1",
    dataset: "dataset-1",
    dataset_name: "Dataset",
    dataset_version: 2,
    dataset_fingerprint: "sha256-a",
    preprocessing_config: { missing_strategy: "keep" },
    generation_job: id,
    model_name: "Gaussian Copula",
    target_column: "result",
    task_type: "classification",
    algorithm: "random_forest",
    test_size: 0.2,
    random_seed: 42,
    seeds: [42, 7],
    successful_repetitions: 2,
    trtr_metrics: { accuracy: 0.9 },
    tstr_metrics: { accuracy: 0.8 },
    status: "completed",
    error_message: "",
    created_at: "",
    completed_at: "",
    ...overrides,
  };
}

describe("experiment comparison helpers", () => {
  it("recognizes a shared dataset and preprocessing basis while surfacing model settings", () => {
    const assessment = assessExperimentCompatibility([
      makeJob("job-1"),
      makeJob("job-2", {
        model_type: "ctgan",
        model_type_display: "CTGAN",
        model_config: { epochs: 300 },
      }),
    ]);

    expect(assessment.comparable).toBe(true);
    expect(assessment.directlyComparable).toBe(false);
    expect(assessment.differences).toEqual([]);
    expect(assessment.settingDifferences.some((value) => value.startsWith("Model type:"))).toBe(true);
    expect(
      assessment.settingDifferences.some((value) => value.startsWith("Model configuration:"))
    ).toBe(true);
  });

  it.each([
    ["dataset version", { metadata_version: 3 }],
    ["dataset fingerprint", { dataset_fingerprint: "sha256-b" }],
  ])("detects an incompatible %s", (_label, override) => {
    const assessment = assessExperimentCompatibility([
      makeJob("job-1"),
      makeJob("job-2", override),
    ]);

    expect(assessment.comparable).toBe(false);
    expect(assessment.differences.join(" ")).toMatch(/differs/);
  });

  it("does not rank missing metrics as zero", () => {
    expect(numericMetric(null)).toBeNull();
    expect(numericMetric(Number.NaN)).toBeNull();
    expect(
      rankMetricValues(
        [
          { id: "job-1", value: null },
          { id: "job-2", value: 0.75 },
        ],
        "higher"
      )
    ).toEqual({ available: 1, bestIds: ["job-2"], tied: false });
    expect(FIDELITY_QUALITY_METRICS[0].direction).toBe("higher");
  });

  it("uses the intended direction for empirical privacy indicators", () => {
    expect(
      Object.fromEntries(PRIVACY_METRICS.map(({ key, direction }) => [key, direction]))
    ).toEqual({
      dcr_baseline_protection: "higher",
      disclosure_protection: "higher",
      exact_duplicate_rate: "lower",
      near_duplicate_rate: "lower",
      membership_inference_risk: "lower",
    });
  });

  it("keeps classification and regression utility metrics task-specific", () => {
    expect(getUtilityMetrics("classification").map((metric) => metric.key)).toEqual([
      "accuracy",
      "macro_f1",
      "precision",
      "recall",
      "roc_auc",
    ]);
    expect(getUtilityMetrics("regression").map((metric) => metric.key)).toEqual([
      "r2",
      "rmse",
      "mae",
    ]);
  });

  it("rejects utility comparisons when task or other group context differs", () => {
    expect(
      assessUtilityGroupCompatibility([
        makeUtility("job-1"),
        makeUtility("job-2", { task_type: "regression" }),
      ])
    ).toContain("Task type differs within this group.");
  });
});
