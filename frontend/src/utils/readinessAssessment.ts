import type { DatasetProfile, ModelType } from "../types";
export type ReadinessLevel = "ready" | "caution" | "not_ready";

export interface ReadinessIssue{
    severity: "critical" | "warning" | "info";
    title: string;
    description: string;
    recommendation: string;
}

export interface ModelRecommendation {
    model: ModelType;
    label: string;
    suitability: "recommended" | "caution" | "not_recommended";
    reason: string;
}

export interface ReadinessAssessment {
  score: number;
  level: ReadinessLevel;
  summary: string;
  issues: ReadinessIssue[];
  recommendations: string[];
  modelRecommendations: ModelRecommendation[];
}

export function assessDatasetReadiness(
  profile: DatasetProfile
): ReadinessAssessment {
  const issues: ReadinessIssue[] = [];
  const recommendations: string[] = [];

  const rows = profile.row_count;
  const columns = profile.columns ?? [];

  const identifierCount = profile.identifier_candidates?.length ?? 0;
  const constantCount =
    profile.constant_columns?.length ??
    columns.filter((column) => column.is_constant).length;
  const invalidNumericCount =
    profile.invalid_numeric_columns?.length ??
    columns.filter((column) => column.has_invalid_numeric).length;

  const modelingColumns = columns.filter(
    (column) =>
      !column.is_identifier &&
      !column.is_constant &&
      column.unique_count > 1
  );

  let score = 100;

  if (rows < 10) {
    score -= 50;
    issues.push({
      severity: "critical",
      title: "Insufficient dataset size",
      description: `Only ${rows} records are available.`,
      recommendation: "Provide at least 10 records before attempting generation.",
    });
  } else if (rows < 50) {
    score -= 25;
    issues.push({
      severity: "warning",
      title: "Small dataset",
      description: `${rows} records may be insufficient for reliable model learning.`,
      recommendation: "Consider collecting more records. CTGAN and TVAE may underfit.",
    });
  } else if (rows < 500) {
    score -= 10;
    issues.push({
      severity: "info",
      title: "Moderate dataset size",
      description: `${rows} records are available for model training.`,
      recommendation: "Compare results carefully, especially for deep-learning models.",
    });
  }

  if (profile.missing_pct > 20) {
    score -= 20;
    issues.push({
      severity: "critical",
      title: "High missing-value rate",
      description: `${profile.missing_pct}% of dataset cells are missing.`,
      recommendation: "Review missing-value patterns and choose an appropriate treatment.",
    });
  } else if (profile.missing_pct > 5) {
    score -= 10;
    issues.push({
      severity: "warning",
      title: "Missing values detected",
      description: `${profile.missing_pct}% of dataset cells are missing.`,
      recommendation: "Review whether missing values should be retained or imputed.",
    });
  }

  if (profile.duplicate_rows > 0) {
    score -= Math.min(15, profile.duplicate_rows / Math.max(rows, 1) * 100);
    issues.push({
      severity: "warning",
      title: "Duplicate records detected",
      description: `${profile.duplicate_rows} duplicate rows were found.`,
      recommendation: "Inspect duplicate records before deciding whether to remove them.",
    });
  }

  if (constantCount > 0) {
    score -= Math.min(15, constantCount * 3);
    issues.push({
      severity: "warning",
      title: "Constant columns detected",
      description: `${constantCount} columns contain no variation.`,
      recommendation: "Review constant columns and consider excluding them from modelling.",
    });
  }

  if (invalidNumericCount > 0) {
    score -= Math.min(15, invalidNumericCount * 5);
    issues.push({
      severity: "warning",
      title: "Inconsistent numeric values",
      description: `${invalidNumericCount} columns contain mixed or invalid numeric values.`,
      recommendation: "Clean and standardise these columns before generation.",
    });
  }

  if (identifierCount > 0) {
    issues.push({
      severity: "info",
      title: "Potential identifiers detected",
      description: `${identifierCount} columns may contain direct identifiers.`,
      recommendation: "Review identifier columns and exclude direct identifiers from model inputs.",
    });
  }

  if (modelingColumns.length === 0) {
    score = 0;
    issues.push({
      severity: "critical",
      title: "No usable modelling columns",
      description: "No non-identifier columns with variation were identified.",
      recommendation: "Review column types and exclusions before generating synthetic data.",
    });
  }

  if (profile.quasi_identifier_candidates?.length) {
    issues.push({
      severity: "warning",
      title: "Potential quasi-identifiers",
      description: `${profile.quasi_identifier_candidates.length} columns may contribute to re-identification when combined.`,
      recommendation: "Review quasi-identifier selections in the privacy configuration.",
    });
  }

  if (profile.sensitive_candidates?.length) {
    issues.push({
      severity: "warning",
      title: "Potential sensitive attributes",
      description: `${profile.sensitive_candidates.length} columns may contain sensitive information.`,
      recommendation: "Review sensitive attribute selections before evaluating privacy risk.",
    });
  }

  score = Math.max(0, Math.min(100, Math.round(score)));

  const level: ReadinessLevel =
    rows < 10 || modelingColumns.length === 0
      ? "not_ready"
      : issues.some((issue) => issue.severity === "critical")
        ? "caution"
        : score >= 80
          ? "ready"
          : score >= 50
            ? "caution"
            : "not_ready";

  if (rows < 10) {
    recommendations.push("Provide at least 10 records before attempting generation.");
  } else if (rows < 50) {
    recommendations.push("Consider collecting more records. CTGAN and TVAE may underfit.");
  } else if (rows < 500) {
    recommendations.push("Compare results carefully, especially for deep-learning models.");
  }

  if (profile.missing_pct > 5) {
    recommendations.push("Review missing-value treatment.");
  }

  if (constantCount > 0) {
    recommendations.push("Review constant columns for exclusion.");
  }

  if (invalidNumericCount > 0) {
    recommendations.push("Standardise inconsistent numeric columns.");
  }

  if (identifierCount > 0) {
    recommendations.push("Confirm direct identifier exclusions.");
  }

  if (profile.quasi_identifier_candidates?.length) {
    recommendations.push("Review privacy configuration.");
  }

  if (profile.sensitive_candidates?.length) {
    recommendations.push("Review sensitive attribute selections before evaluating privacy risk.");
  }

  if (recommendations.length === 0) {
    recommendations.push("No major structural preprocessing concerns were detected.");
  }

  const modelRecommendations: ModelRecommendation[] = [
    {
      model: "gaussian_copula",
      label: "Gaussian Copula",
      suitability:
        rows >= 10 && modelingColumns.length > 0
          ? "recommended"
          : "not_recommended",
      reason:
        modelingColumns.length === 0
          ? "No usable modelling columns were identified for this dataset."
          : rows < 10
            ? "Fewer than 10 records are available, below this assessment's minimum size heuristic."
            : "A statistical baseline that this assessment considers for datasets with at least 10 records and usable columns.",
    },
    {
      model: "ctgan",
      label: "CTGAN",
      suitability:
        rows >= 500 && modelingColumns.length > 0
          ? "recommended"
          : rows >= 50 && modelingColumns.length > 0
            ? "caution"
            : "not_recommended",
      reason:
        modelingColumns.length === 0
          ? "No usable modelling columns were identified for this dataset."
          : rows < 50
            ? "Fewer than 50 records are available; this deep-learning model may underfit at this size."
            : rows < 500
              ? "With 50–499 records, this model may be worth comparing but could need more data and careful tuning."
              : "With at least 500 records, this assessment considers CTGAN a candidate; performance still depends on tuning and data structure.",
    },
    {
      model: "tvae",
      label: "TVAE",
      suitability:
        rows >= 500 && modelingColumns.length > 0
          ? "recommended"
          : rows >= 50 && modelingColumns.length > 0
            ? "caution"
            : "not_recommended",
      reason:
        modelingColumns.length === 0
          ? "No usable modelling columns were identified for this dataset."
          : rows < 50
            ? "Fewer than 50 records are available; this deep-learning model may underfit at this size."
            : rows < 500
              ? "With 50–499 records, this model may be worth comparing but could need more data and careful tuning."
              : "With at least 500 records, this assessment considers TVAE a candidate; performance still depends on tuning and data structure.",
    },
  ];

  return {
    score,
    level,
    summary:
      level === "ready"
        ? "The dataset appears structurally ready for synthetic data generation."
        : level === "caution"
          ? "The dataset can be used, but some issues should be reviewed first."
          : "The dataset has important structural problems that should be addressed first.",
    issues,
    recommendations,
    modelRecommendations,
  };
}