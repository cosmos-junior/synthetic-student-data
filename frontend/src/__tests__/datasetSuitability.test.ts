import { describe, expect, it } from "vitest";
import type { ColumnProfile, DatasetProfile } from "../types";
import { assessDatasetReadiness } from "../utils/readinessAssessment";
import { assessDatasetSuitability } from "../utils/datasetSuitability";

function column(
  name: string,
  overrides: Partial<ColumnProfile> = {}
): ColumnProfile {
  return {
    name,
    detected_sdtype: "numerical",
    pandas_dtype: "float64",
    missing_count: 0,
    missing_pct: 0,
    unique_count: 100,
    is_constant: false,
    has_invalid_numeric: false,
    rare_category_count: 0,
    is_identifier: false,
    is_sensitive: false,
    stats: {
      min: 0,
      max: 100,
      mean: 50,
      median: 50,
      std: 10,
      outlier_count: 0,
      outlier_pct: 0,
    },
    ...overrides,
  };
}

function profile(overrides: Partial<DatasetProfile> = {}): DatasetProfile {
  const columns = overrides.columns ?? [
    column("measurement"),
    column("group", {
      detected_sdtype: "categorical",
      pandas_dtype: "object",
      unique_count: 4,
      stats: undefined,
      top_categories: { north: 30, south: 25, east: 25, west: 20 },
    }),
  ];
  return {
    row_count: 100,
    column_count: columns.length,
    duplicate_rows: 0,
    missing_count: 0,
    missing_pct: 0,
    numerical_columns: ["measurement"],
    categorical_columns: ["group"],
    boolean_columns: [],
    datetime_columns: [],
    identifier_candidates: [],
    sensitive_candidates: [],
    constant_columns: [],
    invalid_numeric_columns: [],
    columns,
    correlation_matrix: {},
    ...overrides,
  };
}

function recommendations(dataset: DatasetProfile = profile()) {
  return assessDatasetSuitability(dataset, assessDatasetReadiness(dataset))
    .preprocessingRecommendations;
}

describe("dataset suitability recommendations", () => {
  it("summarizes numeric and categorical distribution values from stored profile statistics", () => {
    const dataset = profile();
    const result = assessDatasetSuitability(dataset, assessDatasetReadiness(dataset));

    expect(result.columnDistributions).toContain(
      "measurement (numerical): min 0, median 50, max 100, SD 10; IQR outlier flags 0."
    );
    expect(result.columnDistributions).toContain(
      "group (categorical): 4 distinct values; largest stored category 30.0%; rare-category flags 0."
    );
  });

  it("reports measured missing-value counts and percentages with an actionable review", () => {
    const result = recommendations(
      profile({
        missing_count: 10,
        missing_pct: 5,
        columns: [
          column("measurement", { missing_count: 10, missing_pct: 10 }),
          column("group", {
            detected_sdtype: "categorical",
            pandas_dtype: "object",
            unique_count: 4,
            missing_count: 0,
            missing_pct: 0,
            stats: undefined,
            top_categories: { north: 30, south: 25, east: 25, west: 20 },
          }),
        ],
      })
    );
    expect(result).toContainEqual(
      expect.objectContaining({
        issue: "Missing values",
        evidence: expect.stringContaining("measurement: 10 (10% of rows)"),
        severity: "moderate",
        beforeGeneration: true,
        action: expect.stringContaining("keep, drop, or imputation"),
      })
    );
  });

  it("retains dataset-level missingness when column details are unavailable", () => {
    const result = recommendations(
      profile({
        missing_count: 12,
        missing_pct: 6,
        columns: [],
        column_count: 2,
      })
    );
    expect(result[0].issue).toBe("Missing values");
    expect(result[0].evidence).toContain("12 missing cells (6% of cells)");
    expect(result[0].beforeGeneration).toBe(true);
  });

  it("recommends review rather than automatic deletion of measured duplicate rows", () => {
    const duplicate = recommendations(profile({ duplicate_rows: 7 })).find(
      (item) => item.issue === "Duplicate records"
    );
    expect(duplicate?.evidence).toContain("7 duplicate rows");
    expect(duplicate?.action).toContain("remove only if they are accidental");
    expect(duplicate?.beforeGeneration).toBe(true);
  });

  it("finds constant and identifier columns from either profile summary or column flags", () => {
    const result = recommendations(
      profile({
        constant_columns: undefined,
        identifier_candidates: [],
        columns: [
          column("fixed", { unique_count: 1, is_constant: true }),
          column("record_code", {
            detected_sdtype: "id",
            unique_count: 100,
            is_identifier: true,
          }),
        ],
      })
    );
    expect(result.map((item) => item.issue)).toContain("Constant columns");
    expect(result).toContainEqual(
      expect.objectContaining({
        issue: "Potential identifier columns",
        evidence: "record_code",
        severity: "high",
      })
    );
  });

  it("screens high-cardinality and near-constant categorical columns using stored counts", () => {
    const result = recommendations(
      profile({
        columns: [
          column("segment", {
            detected_sdtype: "categorical",
            pandas_dtype: "object",
            unique_count: 25,
            stats: undefined,
            top_categories: { common: 98, rare: 2 },
          }),
        ],
      })
    );
    expect(result.map((item) => item.issue)).toContain(
      "High-cardinality categorical columns"
    );
    expect(result.map((item) => item.issue)).toContain(
      "Potential near-constant categorical columns"
    );
    expect(result.find((item) => item.issue.includes("near-constant"))?.evidence)
      .toContain("at least 95%");
  });

  it("does not mistake profiled missing-value sentinels for dominant categories", () => {
    const result = recommendations(
      profile({
        row_count: 100,
        columns: [
          column("segment", {
            detected_sdtype: "categorical",
            pandas_dtype: "object",
            unique_count: 2,
            missing_count: 90,
            missing_pct: 90,
            stats: undefined,
            top_categories: { "nan": 90, rare: 5, common: 5 },
          }),
        ],
      })
    );
    expect(result.map((item) => item.issue)).not.toContain(
      "Potential near-constant categorical columns"
    );
  });

  it("uses persisted outlier and invalid-numeric flags and identifies unsupported checks", () => {
    const dataset = profile({
      invalid_numeric_columns: undefined,
      columns: [
        column("amount", {
          has_invalid_numeric: true,
          stats: {
            min: 0,
            max: 1000,
            mean: 55,
            median: 30,
            std: 200,
            outlier_count: 2,
            outlier_pct: 2,
          },
        }),
      ],
    });
    const result = assessDatasetSuitability(dataset, assessDatasetReadiness(dataset));
    expect(result.preprocessingRecommendations.map((item) => item.issue)).toContain(
      "Mixed or invalid numeric values"
    );
    expect(result.preprocessingRecommendations.map((item) => item.issue)).toContain(
      "Potential numerical outliers"
    );
    expect(result.profilingLimitations.join(" ")).toContain(
      "Duplicate-column detection is not included"
    );
  });

  it("compares all implemented models using profile size and features without declaring a winner", () => {
    const dataset = profile({
      row_count: 600,
      columns: [
        column("measurement"),
        column("group", {
          detected_sdtype: "categorical",
          pandas_dtype: "object",
          unique_count: 4,
          stats: undefined,
          top_categories: { north: 30, south: 25, east: 25, west: 20 },
        }),
      ],
      correlation_matrix: { measurement: { measurement: 1 } },
    });
    const result = assessDatasetSuitability(dataset, assessDatasetReadiness(dataset));
    expect(result.modelRecommendations.map((item) => item.model)).toEqual([
      "gaussian_copula",
      "ctgan",
      "tvae",
    ]);
    expect(result.modelRecommendations.every((item) => item.suitability === "recommended")).toBe(true);
    expect(result.modelRecommendations[0].consider).toContain("numerical and categorical");
    expect(result.modelRecommendations[0].consider).toContain("correlations");
    expect(result.modelRecommendations.every((item) => item.advantages.length > 0 && item.limitations.length > 0)).toBe(true);
  });

  it("handles incomplete profiles without inventing features or student-specific rules", () => {
    const dataset = profile({
      row_count: 0,
      column_count: 2,
      columns: [],
      numerical_columns: [],
      categorical_columns: [],
      boolean_columns: [],
      datetime_columns: [],
      correlation_matrix: {},
    });
    const result = assessDatasetSuitability(dataset, assessDatasetReadiness(dataset));
    expect(result.profileComplete).toBe(false);
    expect(result.dataCharacteristics).toEqual(["0 rows × 2 columns in the stored profile."]);
    expect(result.preprocessingRecommendations).toHaveLength(1);
    expect(result.modelRecommendations.every((item) => item.suitability === "not_recommended")).toBe(true);
    expect(JSON.stringify(result)).not.toContain("student_id");
    expect(JSON.stringify(result)).not.toContain("academic_status");
  });
});
