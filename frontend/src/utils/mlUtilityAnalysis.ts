import type { MLUtilityEvaluation } from "../types";

export interface UtilityMetric {
  key: string;
  label: string;
  direction: "higher" | "lower";
  description: string;
}

export interface MetricComparison {
  trtr: number | null;
  tstr: number | null;
  difference: number | null;
  outcome: "tstr_better" | "trtr_better" | "equal" | "unavailable";
  interpretation: string;
}

const CLASSIFICATION_METRICS: UtilityMetric[] = [
  {
    key: "accuracy",
    label: "Accuracy",
    direction: "higher",
    description: "Proportion of predictions that are correct; higher is better (0–1).",
  },
  {
    key: "precision",
    label: "Macro precision",
    direction: "higher",
    description: "Macro-averaged precision across classes; higher is better (0–1).",
  },
  {
    key: "recall",
    label: "Macro recall",
    direction: "higher",
    description: "Macro-averaged recall across classes; higher is better (0–1).",
  },
  {
    key: "macro_f1",
    label: "Macro-F1",
    direction: "higher",
    description: "Macro-averaged F1 across classes; higher is better (0–1).",
  },
  {
    key: "roc_auc",
    label: "ROC-AUC",
    direction: "higher",
    description: "Area under the ROC curve; higher is better (0–1). May be unavailable for multi-class targets.",
  },
];

const REGRESSION_METRICS: UtilityMetric[] = [
  {
    key: "mae",
    label: "MAE",
    direction: "lower",
    description: "Mean absolute prediction error in the target column's units; lower is better.",
  },
  {
    key: "rmse",
    label: "RMSE",
    direction: "lower",
    description: "Root mean squared prediction error in the target column's units; lower is better.",
  },
  {
    key: "r2",
    label: "R²",
    direction: "higher",
    description: "Coefficient of determination; higher is better and values may be negative.",
  },
];

export function getUtilityMetrics(
  taskType: MLUtilityEvaluation["task_type"]
): UtilityMetric[] {
  return taskType === "classification"
    ? CLASSIFICATION_METRICS
    : REGRESSION_METRICS;
}

export function numericMetric(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function getAvailableUtilityMetrics(
  evaluations: readonly MLUtilityEvaluation[]
): UtilityMetric[] {
  const taskType = evaluations[0]?.task_type;
  if (!taskType) return [];
  return getUtilityMetrics(taskType).filter((metric) =>
    evaluations.some(
      (evaluation) =>
        numericMetric(evaluation.trtr_metrics?.[metric.key]) !== null ||
        numericMetric(evaluation.tstr_metrics?.[metric.key]) !== null
    )
  );
}

export function getEvaluationSeeds(
  evaluation: MLUtilityEvaluation
): number[] | null {
  const persistedSeeds = Array.isArray(evaluation.seeds)
    ? evaluation.seeds.filter((seed) => Number.isInteger(seed))
    : [];
  if (persistedSeeds.length > 0) return persistedSeeds;

  const metricSeeds = evaluation.trtr_metrics?.seeds;
  if (Array.isArray(metricSeeds)) {
    const validSeeds = metricSeeds.filter((seed): seed is number => Number.isInteger(seed));
    if (validSeeds.length > 0) return validSeeds;
  }

  return Number.isInteger(evaluation.random_seed)
    ? [evaluation.random_seed]
    : null;
}

export function formatMeanAndStd(mean: unknown, standardDeviation: unknown): string {
  const meanValue = numericMetric(mean);
  if (meanValue === null) return "N/A";
  const stdValue = numericMetric(standardDeviation);
  return stdValue === null
    ? `${meanValue.toFixed(4)} (SD N/A)`
    : `${meanValue.toFixed(4)} ± ${stdValue.toFixed(4)}`;
}

export function formatMetricDifference(difference: number | null): string {
  if (difference === null) return "N/A";
  return `${difference > 0 ? "+" : ""}${difference.toFixed(4)}`;
}

export function compareUtilityMetric(
  evaluation: MLUtilityEvaluation,
  metric: UtilityMetric
): MetricComparison {
  const trtr = numericMetric(evaluation.trtr_metrics?.[metric.key]);
  const tstr = numericMetric(evaluation.tstr_metrics?.[metric.key]);
  if (trtr === null || tstr === null) {
    return {
      trtr,
      tstr,
      difference: null,
      outcome: "unavailable",
      interpretation: "TRTR or TSTR result is unavailable.",
    };
  }

  const difference = tstr - trtr;
  if (difference === 0) {
    return {
      trtr,
      tstr,
      difference,
      outcome: "equal",
      interpretation: "TSTR matches the TRTR baseline on this metric.",
    };
  }

  const tstrIsBetter =
    metric.direction === "higher" ? difference > 0 : difference < 0;
  return {
    trtr,
    tstr,
    difference,
    outcome: tstrIsBetter ? "tstr_better" : "trtr_better",
    interpretation: tstrIsBetter
      ? `TSTR is ${Math.abs(difference).toFixed(4)} ${metric.direction === "higher" ? "higher" : "lower"} than TRTR; this favors TSTR on this metric.`
      : `TSTR is ${Math.abs(difference).toFixed(4)} ${metric.direction === "higher" ? "lower" : "higher"} than TRTR; this favors TRTR on this metric.`,
  };
}

export function summarizeUtilityMetric(
  evaluations: readonly MLUtilityEvaluation[],
  metric: UtilityMetric
): string {
  const comparisons = evaluations.map((evaluation) =>
    compareUtilityMetric(evaluation, metric)
  );
  const available = comparisons.filter(
    (comparison) => comparison.outcome !== "unavailable"
  );
  if (available.length === 0) {
    return `${metric.label}: no paired TRTR/TSTR values are available.`;
  }

  const tstrBetter = available.filter(
    (comparison) => comparison.outcome === "tstr_better"
  ).length;
  const trtrBetter = available.filter(
    (comparison) => comparison.outcome === "trtr_better"
  ).length;
  const equal = available.filter(
    (comparison) => comparison.outcome === "equal"
  ).length;
  const largestGapIndex = comparisons.reduce<number | null>((largest, comparison, index) => {
    if (comparison.difference === null) return largest;
    if (largest === null) return index;
    return Math.abs(comparison.difference) >
      Math.abs(comparisons[largest].difference ?? 0)
      ? index
      : largest;
  }, null);
  const largestGap =
    largestGapIndex === null
      ? ""
      : ` Largest absolute gap: ${evaluations[largestGapIndex].model_name} (TSTR − TRTR ${formatMetricDifference(comparisons[largestGapIndex].difference)}).`;
  return `${metric.label}: TSTR was better in ${tstrBetter}, TRTR was better in ${trtrBetter}, and they were equal in ${equal} of ${available.length} paired model result${available.length === 1 ? "" : "s"}.${largestGap}`;
}
