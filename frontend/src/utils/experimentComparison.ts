import type { GenerationJob, MLUtilityEvaluation } from "../types";

export interface ComparisonMetric {
  key: string;
  label: string;
  direction: "higher" | "lower";
}

export interface MetricRanking {
  available: number;
  bestIds: string[];
  tied: boolean;
}

export interface ExperimentCompatibility {
  comparable: boolean;
  directlyComparable: boolean;
  differences: string[];
  settingDifferences: string[];
}

export const FIDELITY_QUALITY_METRICS: ComparisonMetric[] = [
  { key: "quality_overall", label: "Overall quality", direction: "higher" },
  { key: "column_shapes", label: "Column shapes", direction: "higher" },
  { key: "column_pair_trends", label: "Column pair trends", direction: "higher" },
  { key: "data_validity", label: "Data validity", direction: "higher" },
  { key: "rare_category_preservation", label: "Rare category preservation", direction: "higher" },
  { key: "missing_value_similarity", label: "Missing value similarity", direction: "higher" },
];

export const FIDELITY_DISTANCE_METRICS: ComparisonMetric[] = [
  { key: "wasserstein_mean", label: "Wasserstein distance", direction: "lower" },
  { key: "correlation_mae", label: "Correlation MAE", direction: "lower" },
];

export const PRIVACY_METRICS: ComparisonMetric[] = [
  { key: "dcr_baseline_protection", label: "DCR baseline protection", direction: "higher" },
  { key: "disclosure_protection", label: "Disclosure protection", direction: "higher" },
  { key: "exact_duplicate_rate", label: "Exact duplicate rate", direction: "lower" },
  { key: "near_duplicate_rate", label: "Near duplicate rate", direction: "lower" },
  { key: "membership_inference_risk", label: "Membership inference risk", direction: "lower" },
];

export function getUtilityMetrics(taskType: MLUtilityEvaluation["task_type"]): ComparisonMetric[] {
  return taskType === "classification"
    ? [
        { key: "accuracy", label: "Accuracy", direction: "higher" },
        { key: "macro_f1", label: "Macro-F1", direction: "higher" },
        { key: "precision", label: "Macro precision", direction: "higher" },
        { key: "recall", label: "Macro recall", direction: "higher" },
        { key: "roc_auc", label: "ROC-AUC", direction: "higher" },
      ]
    : [
        { key: "r2", label: "R²", direction: "higher" },
        { key: "rmse", label: "RMSE", direction: "lower" },
        { key: "mae", label: "MAE", direction: "lower" },
      ];
}

export function numericMetric(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function rankMetricValues(
  values: { id: string; value: number | null }[],
  direction: ComparisonMetric["direction"]
): MetricRanking {
  const availableValues = values.filter(
    (entry): entry is { id: string; value: number } => entry.value !== null
  );
  if (availableValues.length === 0) {
    return { available: 0, bestIds: [], tied: false };
  }

  const bestValue = availableValues.reduce(
    (best, entry) =>
      direction === "higher"
        ? Math.max(best, entry.value)
        : Math.min(best, entry.value),
    availableValues[0].value
  );
  const bestIds = availableValues
    .filter((entry) => entry.value === bestValue)
    .map((entry) => entry.id);

  return {
    available: availableValues.length,
    bestIds,
    tied: bestIds.length > 1,
  };
}

function stableSerialize(value: unknown): string {
  if (Array.isArray(value)) {
    return `[${value.map(stableSerialize).join(",")}]`;
  }
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    return `{${Object.keys(record)
      .sort()
      .map((key) => `${JSON.stringify(key)}:${stableSerialize(record[key])}`)
      .join(",")}}`;
  }
  return JSON.stringify(value) ?? String(value);
}

function comparableField(
  jobs: readonly GenerationJob[],
  label: string,
  getValue: (job: GenerationJob) => unknown
): string | null {
  const values = jobs.map(getValue);
  if (values.some((value) => value === undefined || value === null || value === "")) {
    return `${label} is missing for at least one experiment.`;
  }
  if (new Set(values.map(stableSerialize)).size > 1) {
    return `${label} differs between selected experiments.`;
  }
  return null;
}

function settingDifference(
  jobs: readonly GenerationJob[],
  label: string,
  getValue: (job: GenerationJob) => unknown
): string | null {
  const values = jobs.map(getValue);
  if (new Set(values.map(stableSerialize)).size <= 1) return null;
  return `${label}: ${jobs
    .map((job, index) => `${job.model_type_display} (${job.id.slice(0, 8)}) = ${stableSerialize(values[index])}`)
    .join("; ")}`;
}

export function assessExperimentCompatibility(
  jobs: readonly GenerationJob[]
): ExperimentCompatibility {
  if (jobs.length < 2) {
    return {
      comparable: false,
      directlyComparable: false,
      differences: ["Select at least two completed experiments to compare."],
      settingDifferences: [],
    };
  }

  const differences = [
    comparableField(jobs, "Dataset fingerprint", (job) => job.dataset_fingerprint),
    comparableField(jobs, "Dataset version", (job) => job.metadata_version),
    comparableField(jobs, "Training row count", (job) => job.training_row_count),
    comparableField(jobs, "Generated row count", (job) => job.summary_stats?.num_records),
    comparableField(jobs, "Requested row count", (job) => job.num_rows),
    comparableField(jobs, "Preprocessing snapshot", (job) => job.preprocessing_config_snapshot),
    comparableField(jobs, "Applied preprocessing decisions", (job) => job.preprocessing_decisions),
    comparableField(jobs, "Privacy configuration", (job) => job.privacy_config_snapshot),
  ].filter((difference): difference is string => difference !== null);

  const settingDifferences = [
    settingDifference(jobs, "Model type", (job) => job.model_type),
    settingDifference(jobs, "Model configuration", (job) => job.model_config),
    settingDifference(jobs, "Random seed", (job) => job.random_seed),
    settingDifference(jobs, "Epoch count", (job) => job.epochs),
    settingDifference(jobs, "Batch size", (job) => job.batch_size),
  ].filter((difference): difference is string => difference !== null);

  return {
    comparable: differences.length === 0,
    directlyComparable:
      differences.length === 0 &&
      settingDifferences.every((difference) => difference.startsWith("Model type:")),
    differences,
    settingDifferences,
  };
}

function compareUtilityField(
  evaluations: readonly MLUtilityEvaluation[],
  label: string,
  getValue: (evaluation: MLUtilityEvaluation) => unknown
): string | null {
  const values = evaluations.map(getValue);
  if (values.some((value) => value === undefined || value === null || value === "")) {
    return `${label} is missing for at least one result.`;
  }
  if (new Set(values.map(stableSerialize)).size > 1) {
    return `${label} differs within this group.`;
  }
  return null;
}

export function assessUtilityGroupCompatibility(
  evaluations: readonly MLUtilityEvaluation[]
): string[] {
  if (evaluations.length < 2) return ["Fewer than two selected experiments have completed utility results in this group."];

  return [
    compareUtilityField(evaluations, "Dataset version", (evaluation) => evaluation.dataset_version),
    compareUtilityField(evaluations, "Dataset fingerprint", (evaluation) => evaluation.dataset_fingerprint),
    compareUtilityField(evaluations, "Preprocessing configuration", (evaluation) => evaluation.preprocessing_config),
    compareUtilityField(evaluations, "Target", (evaluation) => evaluation.target_column),
    compareUtilityField(evaluations, "Task type", (evaluation) => evaluation.task_type),
    compareUtilityField(evaluations, "Algorithm", (evaluation) => evaluation.algorithm),
    compareUtilityField(evaluations, "Seed set", (evaluation) => evaluation.seeds),
    compareUtilityField(evaluations, "Test split", (evaluation) => evaluation.test_size),
  ].filter((difference): difference is string => difference !== null);
}
