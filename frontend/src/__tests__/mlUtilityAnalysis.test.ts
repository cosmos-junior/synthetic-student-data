import { describe, expect, it } from "vitest";
import type { MLUtilityEvaluation } from "../types";
import {
  compareUtilityMetric,
  formatMeanAndStd,
  getEvaluationSeeds,
  getUtilityMetrics,
  numericMetric,
  summarizeUtilityMetric,
} from "../utils/mlUtilityAnalysis";

function makeEvaluation(
  overrides: Partial<MLUtilityEvaluation> = {}
): MLUtilityEvaluation {
  return {
    id: "evaluation-1",
    experiment_group: "group-1",
    dataset: "dataset-1",
    dataset_name: "Research dataset",
    dataset_version: 2,
    dataset_fingerprint: "sha256-value",
    preprocessing_config: {},
    generation_job: "job-1",
    model_name: "CTGAN",
    target_column: "outcome",
    task_type: "classification",
    algorithm: "random_forest",
    test_size: 0.2,
    random_seed: 42,
    seeds: [42, 7],
    successful_repetitions: 2,
    trtr_metrics: { accuracy: 0.9, accuracy_std: 0.02 },
    tstr_metrics: { accuracy: 0.85, accuracy_std: 0.04 },
    status: "completed",
    error_message: "",
    created_at: "",
    completed_at: "",
    ...overrides,
  };
}

describe("ML utility analysis", () => {
  it("uses only the backend's classification and regression metric sets", () => {
    expect(getUtilityMetrics("classification").map((metric) => metric.key)).toEqual([
      "accuracy",
      "precision",
      "recall",
      "macro_f1",
      "roc_auc",
    ]);
    expect(getUtilityMetrics("regression").map((metric) => metric.key)).toEqual([
      "mae",
      "rmse",
      "r2",
    ]);
  });

  it("calculates a signed TSTR-minus-TRTR gap using the metric direction", () => {
    const classification = compareUtilityMetric(
      makeEvaluation(),
      getUtilityMetrics("classification")[0]
    );
    expect(classification.difference).toBeCloseTo(-0.05);
    expect(classification.outcome).toBe("trtr_better");

    const regression = makeEvaluation({
      task_type: "regression",
      trtr_metrics: { rmse: 4 },
      tstr_metrics: { rmse: 3.5 },
    });
    const rmse = compareUtilityMetric(regression, getUtilityMetrics("regression")[1]);
    expect(rmse.difference).toBeCloseTo(-0.5);
    expect(rmse.outcome).toBe("tstr_better");
    expect(rmse.interpretation).toContain("favors TSTR");
  });

  it("keeps unavailable metrics null and never substitutes zero", () => {
    const result = compareUtilityMetric(
      makeEvaluation({
        trtr_metrics: { accuracy: 0.9 },
        tstr_metrics: {},
      }),
      getUtilityMetrics("classification")[0]
    );
    expect(result.tstr).toBeNull();
    expect(result.difference).toBeNull();
    expect(result.outcome).toBe("unavailable");
    expect(formatMeanAndStd(undefined, undefined)).toBe("N/A");
    expect(numericMetric(Number.NaN)).toBeNull();
  });

  it("formats persisted standard deviation, including zero, and labels absent SD", () => {
    expect(formatMeanAndStd(0.8, 0)).toBe("0.8000 ± 0.0000");
    expect(formatMeanAndStd(0.8, undefined)).toBe("0.8000 (SD N/A)");
  });

  it("uses persisted seeds and supports legacy records with only a random seed", () => {
    expect(getEvaluationSeeds(makeEvaluation())).toEqual([42, 7]);
    expect(
      getEvaluationSeeds(
        makeEvaluation({
          seeds: [],
          trtr_metrics: { seeds: [11, 12] },
        })
      )
    ).toEqual([11, 12]);
    expect(getEvaluationSeeds(makeEvaluation({ seeds: [] }))).toEqual([42]);
  });

  it("summarizes directional outcomes per metric without combining task scores", () => {
    const results = [
      makeEvaluation(),
      makeEvaluation({
        id: "evaluation-2",
        model_name: "TVAE",
        trtr_metrics: { accuracy: 0.8 },
        tstr_metrics: { accuracy: 0.9 },
      }),
    ];
    expect(
      summarizeUtilityMetric(results, getUtilityMetrics("classification")[0])
    ).toContain("TSTR was better in 1, TRTR was better in 1");
    expect(
      summarizeUtilityMetric(
        [makeEvaluation({ trtr_metrics: {}, tstr_metrics: {} })],
        getUtilityMetrics("classification")[0]
      )
    ).toContain("no paired TRTR/TSTR values");
  });
});
