import { describe, expect, it } from "vitest";
import type { DatasetProfile } from "../types";
import { assessDatasetReadiness } from "../utils/readinessAssessment";

const profile: DatasetProfile = {
  row_count: 100,
  column_count: 3,
  duplicate_rows: 0,
  missing_count: 0,
  missing_pct: 0,
  numerical_columns: ["score"],
  categorical_columns: ["mixed_value"],
  boolean_columns: [],
  datetime_columns: [],
  identifier_candidates: [],
  sensitive_candidates: [],
  columns: [
    {
      name: "constant_value",
      detected_sdtype: "categorical",
      pandas_dtype: "object",
      missing_count: 0,
      missing_pct: 0,
      unique_count: 1,
      is_constant: true,
      has_invalid_numeric: false,
      rare_category_count: 0,
      is_identifier: false,
      is_sensitive: false,
      top_categories: { same: 100 },
    },
    {
      name: "mixed_value",
      detected_sdtype: "categorical",
      pandas_dtype: "object",
      missing_count: 0,
      missing_pct: 0,
      unique_count: 5,
      is_constant: false,
      has_invalid_numeric: true,
      rare_category_count: 0,
      is_identifier: false,
      is_sensitive: false,
      top_categories: {},
    },
    {
      name: "score",
      detected_sdtype: "numerical",
      pandas_dtype: "int64",
      missing_count: 0,
      missing_pct: 0,
      unique_count: 10,
      is_constant: false,
      has_invalid_numeric: false,
      rare_category_count: 0,
      is_identifier: false,
      is_sensitive: false,
      stats: {
        min: 1,
        max: 10,
        mean: 5.5,
        median: 5.5,
        std: 2.9,
        outlier_count: 0,
        outlier_pct: 0,
        iqr_lower_bound: null,
        iqr_upper_bound: null,
        sample_outlier_values: [],
      },
    },
  ],
  correlation_matrix: {},
  suitability: {
    suitable_for_synthesis: true,
    modeling_column_count: 2,
    notes: [],
  },
};

describe("assessDatasetReadiness", () => {
  it("uses backend column flags when optional summary arrays are absent", () => {
    const assessment = assessDatasetReadiness(profile);

    expect(assessment.score).toBe(82);
    expect(assessment.issues.map((issue) => issue.title)).toEqual([
      "Moderate dataset size",
      "Constant columns detected",
      "Inconsistent numeric values",
    ]);
    expect(assessment.modelRecommendations[0].suitability).toBe("recommended");
  });
});
