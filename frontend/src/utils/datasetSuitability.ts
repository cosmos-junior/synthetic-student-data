import type { DatasetProfile, ModelType } from "../types";
import type {
  ModelRecommendation as ReadinessModelRecommendation,
  ReadinessAssessment,
} from "./readinessAssessment";

export type RecommendationSeverity = "high" | "moderate" | "low";

export interface PreprocessingRecommendation {
  issue: string;
  evidence: string;
  whyItMatters: string;
  action: string;
  severity: RecommendationSeverity;
  beforeGeneration: boolean;
}

export interface SuitabilityModelRecommendation {
  model: ModelType;
  label: string;
  suitability: ReadinessModelRecommendation["suitability"];
  reason: string;
  advantages: string[];
  limitations: string[];
  consider: string;
}

export interface DatasetSuitabilityAssessment {
  profileComplete: boolean;
  dataCharacteristics: string[];
  columnDistributions: string[];
  preprocessingRecommendations: PreprocessingRecommendation[];
  modelRecommendations: SuitabilityModelRecommendation[];
  profilingLimitations: string[];
}

function unique(values: string[]): string[] {
  return Array.from(new Set(values.filter((value) => typeof value === "string" && value.length > 0)));
}

function validCount(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0
    ? value
    : null;
}

function profileColumnCount(
  profile: DatasetProfile,
  name: string
): number | null {
  const column = profile.columns?.find((item) => item.name === name);
  return column ? validCount(column.unique_count) : null;
}

function getIdentifierColumns(profile: DatasetProfile): string[] {
  return unique([
    ...(Array.isArray(profile.identifier_candidates) ? profile.identifier_candidates : []),
    ...(Array.isArray(profile.columns)
      ? profile.columns.filter((column) => column.is_identifier).map((column) => column.name)
      : []),
  ]);
}

function getConstantColumns(profile: DatasetProfile): string[] {
  return unique([
    ...(Array.isArray(profile.constant_columns) ? profile.constant_columns : []),
    ...(Array.isArray(profile.columns)
      ? profile.columns
          .filter((column) => column.is_constant || column.unique_count <= 1)
          .map((column) => column.name)
      : []),
  ]);
}

function getInvalidNumericColumns(profile: DatasetProfile): string[] {
  return unique([
    ...(Array.isArray(profile.invalid_numeric_columns) ? profile.invalid_numeric_columns : []),
    ...(Array.isArray(profile.columns)
      ? profile.columns
          .filter((column) => column.has_invalid_numeric)
          .map((column) => column.name)
      : []),
  ]);
}

function getNearConstantCategoricalColumns(profile: DatasetProfile): string[] {
  if (!Array.isArray(profile.columns)) return [];
  return profile.columns
    .filter((column) => {
      if (
        column.detected_sdtype !== "categorical" ||
        column.unique_count <= 1 ||
        column.missing_count !== 0 ||
        !column.top_categories ||
        !Number.isFinite(profile.row_count) ||
        !Number.isFinite(column.missing_count)
      ) {
        return false;
      }
      const observedRows = profile.row_count - column.missing_count;
      if (observedRows <= 0) return false;
      const categoryCounts = Object.values(column.top_categories)
        .map(validCount)
        .filter((count): count is number => count !== null);
      const profiledCount = categoryCounts.reduce((total, count) => total + count, 0);
      return (
        categoryCounts.length > 0 &&
        profiledCount <= observedRows &&
        Math.max(...categoryCounts) / observedRows >= 0.95
      );
    })
    .map((column) => column.name);
}

function getHighCardinalityColumns(profile: DatasetProfile): string[] {
  if (!Array.isArray(profile.columns) || profile.row_count <= 0) return [];
  const screeningThreshold = Math.max(20, Math.ceil(profile.row_count * 0.2));
  return profile.columns
    .filter(
      (column) =>
        column.detected_sdtype === "categorical" &&
        column.unique_count >= screeningThreshold
    )
    .map((column) => column.name);
}

function recommendation(
  issue: string,
  evidence: string,
  whyItMatters: string,
  action: string,
  severity: RecommendationSeverity,
  beforeGeneration = true
): PreprocessingRecommendation {
  return { issue, evidence, whyItMatters, action, severity, beforeGeneration };
}

function formatProfileValue(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value)
    ? String(value)
    : "N/A";
}

function getColumnDistributions(profile: DatasetProfile): string[] {
  if (!Array.isArray(profile.columns)) return [];
  return profile.columns.map((column) => {
    const type = column.detected_sdtype;
    if (type === "numerical" || type === "ordinal") {
      const stats = column.stats;
      if (!stats) return `${column.name} (${type}): numeric distribution summary unavailable.`;
      const outliers =
        validCount(stats.outlier_count) === null
          ? ""
          : `; IQR outlier flags ${stats.outlier_count}`;
      return `${column.name} (${type}): min ${formatProfileValue(stats.min)}, median ${formatProfileValue(stats.median)}, max ${formatProfileValue(stats.max)}, SD ${formatProfileValue(stats.std)}${outliers}.`;
    }

    if (type === "categorical" || type === "boolean") {
      const rareCategoryCount = validCount(column.rare_category_count);
      const topCounts =
        column.missing_count === 0 && column.top_categories
          ? Object.values(column.top_categories)
              .map(validCount)
              .filter((count): count is number => count !== null)
          : [];
      const commonCount = topCounts.length > 0 ? Math.max(...topCounts) : null;
      const dominantShare =
        commonCount !== null && profile.row_count > 0
          ? `; largest stored category ${((commonCount / profile.row_count) * 100).toFixed(1)}%`
          : "";
      const rareCategories =
        rareCategoryCount === null ? "" : `; rare-category flags ${rareCategoryCount}`;
      return `${column.name} (${type}): ${column.unique_count} distinct values${dominantShare}${rareCategories}.`;
    }

    return `${column.name} (${type}): ${column.unique_count} distinct values; distribution detail is not available in the profile.`;
  });
}

function getDataCharacteristics(profile: DatasetProfile): string[] {
  const characteristics: string[] = [];
  if (Number.isFinite(profile.row_count) && Number.isFinite(profile.column_count)) {
    characteristics.push(
      `${profile.row_count} rows × ${profile.column_count} columns in the stored profile.`
    );
  }
  const typeGroups = [
    ["Numerical", profile.numerical_columns],
    ["Categorical", profile.categorical_columns],
    ["Boolean", profile.boolean_columns],
    ["Datetime", profile.datetime_columns],
  ] as const;
  for (const [label, columns] of typeGroups) {
    if (Array.isArray(columns) && columns.length > 0) {
      characteristics.push(`${label}: ${columns.length} profiled column${columns.length === 1 ? "" : "s"}.`);
    }
  }
  const correlations = profile.correlation_matrix;
  if (correlations && typeof correlations === "object") {
    const correlationColumns = Object.keys(correlations).length;
    if (correlationColumns > 0) {
      characteristics.push(
        `A numerical correlation matrix is available for ${correlationColumns} column${correlationColumns === 1 ? "" : "s"}.`
      );
    }
  }
  return characteristics;
}

function describeModelRecommendations(
  profile: DatasetProfile,
  readiness: ReadinessAssessment,
  highCardinalityColumns: string[]
): SuitabilityModelRecommendation[] {
  const rows = validCount(profile.row_count) ?? 0;
  const usableColumnCount = Array.isArray(profile.columns)
    ? profile.columns.filter(
        (column) =>
          !column.is_identifier &&
          !column.is_constant &&
          column.unique_count > 1
      ).length
    : 0;
  const correlationsAvailable =
    !!profile.correlation_matrix &&
    typeof profile.correlation_matrix === "object" &&
    Object.keys(profile.correlation_matrix).length > 0;
  const recommendationByModel = new Map(
    readiness.modelRecommendations.map((item) => [item.model, item])
  );
  const mixedFeatureTypes =
    (profile.numerical_columns?.length ?? 0) > 0 &&
    ((profile.categorical_columns?.length ?? 0) > 0 ||
      (profile.boolean_columns?.length ?? 0) > 0);

  const makeRecommendation = (
    model: ModelType,
    label: string,
    modelSpecificReason: string,
    advantages: string[],
    limitations: string[],
    consider: string
  ): SuitabilityModelRecommendation => {
    const existing = recommendationByModel.get(model);
    const suitability =
      usableColumnCount === 0 || rows < 10
        ? "not_recommended"
        : existing?.suitability ?? "caution";
    return {
      model,
      label,
      suitability,
      reason:
        usableColumnCount === 0
          ? "The profile does not confirm any non-identifier, non-constant columns with variation."
          : `${modelSpecificReason} ${rows} profiled rows and ${usableColumnCount} potentially usable columns are available. ${existing?.reason ?? ""}`.trim(),
      advantages,
      limitations,
      consider,
    };
  };

  const mixedTypeNote = mixedFeatureTypes
    ? "The profile includes both numerical and categorical/boolean columns; review detected SDTypes before generation."
    : "The profile does not show both numerical and categorical/boolean columns.";
  const cardinalityNote = highCardinalityColumns.length
    ? `Review high-cardinality categorical columns: ${highCardinalityColumns.join(", ")}.`
    : "No categorical column crossed this screening rule's high-cardinality threshold.";
  const correlationNote = correlationsAvailable
    ? "The profile contains numerical correlations; compare generated-data fidelity after generation."
    : "No numerical correlation matrix is available to inform relationship-focused model choice.";

  return [
    makeRecommendation(
      "gaussian_copula",
      "Gaussian Copula",
      "A statistical synthesizer is a useful baseline candidate for tabular profiles.",
      [
        "Models column distributions with a Gaussian-copula dependency approach, providing a statistical baseline for comparison.",
        "Does not require configuring neural training epochs or batch size in the existing workflow.",
      ],
      [
        "Its statistical assumptions may not represent every multimodal distribution or complex dependency.",
        "A profile alone cannot establish that it will preserve a dataset's relationships.",
      ],
      `${mixedTypeNote} ${correlationNote} ${cardinalityNote}`
    ),
    makeRecommendation(
      "ctgan",
      "CTGAN",
      "A neural tabular synthesizer may be a candidate when there are enough records to train and compare it.",
      [
        "Uses conditional training for discrete columns alongside continuous data, making it a distinct neural alternative for tabular data.",
        "Can be compared empirically on the same dataset and evaluation settings.",
      ],
      [
        "Requires more training computation and epoch/batch-size choices.",
        "Small datasets may not provide enough examples for stable training.",
      ],
      `${mixedTypeNote} ${cardinalityNote} Treat any suitability label as a screening heuristic, not evidence of expected performance.`
    ),
    makeRecommendation(
      "tvae",
      "TVAE",
      "A variational-autoencoder tabular synthesizer provides another neural candidate for empirical comparison.",
      [
        "Uses a variational-autoencoder approach, providing a different neural training method from CTGAN.",
        "Comparing it under the same evaluation setup can reveal dataset-specific differences.",
      ],
      [
        "Requires more training computation and epoch/batch-size choices.",
        "Small datasets may not provide enough examples for stable training.",
      ],
      `${mixedTypeNote} ${correlationNote} Suitability labels are screening heuristics and do not predict which model will perform best.`
    ),
  ];
}

export function assessDatasetSuitability(
  profile: DatasetProfile,
  readiness: ReadinessAssessment
): DatasetSuitabilityAssessment {
  const columns = Array.isArray(profile.columns) ? profile.columns : [];
  const profileComplete = columns.length > 0 && columns.length === profile.column_count;
  const recommendations: PreprocessingRecommendation[] = [];

  const missingColumns = columns.filter(
    (column) =>
      validCount(column.missing_count) !== null &&
      column.missing_count > 0
  );
  const missingCellCount = validCount(profile.missing_count);
  if (missingColumns.length > 0 || (missingCellCount !== null && missingCellCount > 0)) {
    recommendations.push(
      recommendation(
        "Missing values",
        [
          missingCellCount !== null && missingCellCount > 0
            ? `Dataset: ${missingCellCount} missing cells (${profile.missing_pct}% of cells)`
            : null,
          ...missingColumns.map(
            (column) => `${column.name}: ${column.missing_count} (${column.missing_pct}% of rows)`
          ),
        ]
          .filter((evidence): evidence is string => evidence !== null)
          .join("; "),
        "Missingness can affect metadata detection and model fitting; its pattern and meaning vary by column.",
        "Review missing-value patterns and select an appropriate keep, drop, or imputation strategy in the dataset configuration. Do not change the uploaded original.",
        (validCount(profile.missing_pct) ?? 0) > 20 ||
        missingColumns.some((column) => column.missing_pct > 20)
          ? "high"
          : "moderate"
      )
    );
  }

  if (validCount(profile.duplicate_rows) !== null && profile.duplicate_rows > 0) {
    recommendations.push(
      recommendation(
        "Duplicate records",
        `${profile.duplicate_rows} duplicate rows were recorded by profiling.`,
        "Repeated rows can change the effective weight of records during model fitting and may reflect either genuine repeated observations or accidental duplication.",
        "Inspect duplicate rows and their provenance; remove only if they are accidental and the research protocol permits it.",
        "moderate"
      )
    );
  }

  const identifiers = getIdentifierColumns(profile);
  if (identifiers.length > 0) {
    recommendations.push(
      recommendation(
        "Potential identifier columns",
        identifiers.join(", "),
        "Direct identifiers are generally not useful for learning population-level distributions and can expose record-level information.",
        "Review these columns and configure confirmed identifiers for exclusion from model inputs; preserve the source CSV.",
        "high"
      )
    );
  }

  const constants = getConstantColumns(profile);
  if (constants.length > 0) {
    recommendations.push(
      recommendation(
        "Constant columns",
        constants.join(", "),
        "A feature with no observed variation contributes no distributional information for the synthesizer.",
        "Confirm these columns are genuinely constant and consider excluding them from model inputs.",
        "moderate"
      )
    );
  }

  const nearConstants = getNearConstantCategoricalColumns(profile);
  if (nearConstants.length > 0) {
    recommendations.push(
      recommendation(
        "Potential near-constant categorical columns",
        `${nearConstants.join(", ")} has a profiled category accounting for at least 95% of observed values.`,
        "Highly imbalanced categories can be difficult to reproduce and may make rare values unstable.",
        "Review the category counts and decide whether rare values are meaningful; this 95% rule is a screening heuristic, not a statistical test.",
        "low"
      )
    );
  }

  const highCardinalityColumns = getHighCardinalityColumns(profile);
  if (highCardinalityColumns.length > 0) {
    recommendations.push(
      recommendation(
        "High-cardinality categorical columns",
        highCardinalityColumns
          .map((name) => `${name} (${profileColumnCount(profile, name) ?? "N/A"} distinct values)`)
          .join(", "),
        "Many distinct categories can increase metadata and modeling complexity, and rare categories may be poorly represented.",
        "Review whether these fields should be standardized, grouped, treated as identifiers, or retained for the study. The screen flags at least 20 distinct categories and at least 20% of the row count; this is a heuristic, not a universal cutoff.",
        "moderate"
      )
    );
  }

  const invalidNumericColumns = getInvalidNumericColumns(profile);
  if (invalidNumericColumns.length > 0) {
    recommendations.push(
      recommendation(
        "Mixed or invalid numeric values",
        invalidNumericColumns.join(", "),
        "Values that look partly numeric and partly textual can lead to incorrect type detection or inconsistent treatment.",
        "Inspect the affected values and correct or explicitly categorize them, then review the detected SDType before generation.",
        "high"
      )
    );
  }

  const outlierColumns = columns.filter(
    (column) => validCount(column.stats?.outlier_count) !== null && (column.stats?.outlier_count ?? 0) > 0
  );
  if (outlierColumns.length > 0) {
    recommendations.push(
      recommendation(
        "Potential numerical outliers",
        outlierColumns
          .map((column) => `${column.name}: ${column.stats?.outlier_count} (${column.stats?.outlier_pct ?? "N/A"}%)`)
          .join("; "),
        "Extreme values can influence fitted distributions; IQR flags are candidates for review and are not proof of data errors.",
        "Inspect the recorded IQR outlier details and choose to retain, cap, or remove rows only when justified by the data and study protocol.",
        "low",
        false
      )
    );
  }

  if (recommendations.length === 0) {
    recommendations.push(
      recommendation(
        "No profiled preprocessing concerns",
        "No supported issue was detected in the available profile fields.",
        "Absence of a reported issue is not evidence that the dataset is error-free.",
        "Review data definitions and confirm column types and exclusions before generation.",
        "low",
        false
      )
    );
  }

  const profilingLimitations = [
    "Duplicate-column detection is not included in the persisted profile, so identical columns cannot be confirmed here.",
    "Near-constant screening is available only for categorical columns with stored top-category counts; it does not assess numerical near-constant features.",
    "The stored profile does not identify every invalid or inconsistent value; review data definitions and metadata.",
    "Existing model labels follow row-count heuristics (at least 10 rows for Gaussian Copula; CTGAN/TVAE are cautioned below 500 rows and not recommended below 50); these cutoffs are not validated scientific thresholds.",
    "Model recommendations are heuristic comparisons, not guarantees of fidelity, privacy, or downstream ML utility.",
  ];

  return {
    profileComplete,
    dataCharacteristics: getDataCharacteristics(profile),
    columnDistributions: getColumnDistributions(profile),
    preprocessingRecommendations: recommendations,
    modelRecommendations: describeModelRecommendations(
      profile,
      readiness,
      highCardinalityColumns
    ),
    profilingLimitations,
  };
}
