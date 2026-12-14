import { describe, expect, it } from "vitest";
import type { ColumnProfile, DatasetProfile } from "../types";
import { assessDatasetReadiness } from "../utils/readinessAssessment";

function numericalColumn(
  name = "exam_score",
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
      mean: 65,
      median: 67,
      std: 12,
      outlier_count: 0,
      outlier_pct: 0,
      iqr_lower_bound: 20,
      iqr_upper_bound: 98,
      sample_outlier_values: [],
    },
    ...overrides,
  };
}

function categoricalColumn(
  name = "programme",
  overrides: Partial<ColumnProfile> = {}
): ColumnProfile {
  return {
    name,
    detected_sdtype: "categorical",
    pandas_dtype: "object",
    missing_count: 0,
    missing_pct: 0,
    unique_count: 4,
    is_constant: false,
    has_invalid_numeric: false,
    is_identifier: false,
    is_sensitive: false,
    rare_category_count: 0,
    top_categories: {
      Science: 240,
      Arts: 180,
      Business: 120,
      Education: 60,
    },
    ...overrides,
  };
}

function makeProfile(overrides: Partial<DatasetProfile> = {}): DatasetProfile {
  const profile: DatasetProfile = {
    row_count: 600,
    column_count: 2,
    duplicate_rows: 0,
    missing_count: 0,
    missing_pct: 0,
    numerical_columns: ["exam_score"],
    categorical_columns: ["programme"],
    boolean_columns: [],
    datetime_columns: [],
    identifier_candidates: [],
    sensitive_candidates: [],
    columns: [numericalColumn(), categoricalColumn()],
    correlation_matrix: {},
    ...overrides,
  };
  const modelingColumnCount = profile.columns.filter(
    (column) =>
      !column.is_identifier &&
      !column.is_constant &&
      column.unique_count > 1
  ).length;

  return {
    ...profile,
    suitability: {
      suitable_for_synthesis: profile.row_count >= 10 && modelingColumnCount > 0,
      modeling_column_count: modelingColumnCount,
      notes: [],
    },
  };
}

describe("assessDatasetReadiness", () => {
  it("classifies a sufficiently large, usable dataset as ready", () => {
    const assessment = assessDatasetReadiness(makeProfile());

    expect(assessment.score).toBe(100);
    expect(assessment.level).toBe("ready");
    expect(assessment.issues).toHaveLength(0);
    expect(assessment.recommendations).toEqual([
      "No major structural preprocessing concerns were detected.",
    ]);
  });

  it("reports missing values and recommends reviewing their treatment", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({ missing_count: 120, missing_pct: 10 })
    );

    expect(assessment.level).toBe("ready");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({
        title: "Missing values detected",
        severity: "warning",
      })
    );
    expect(assessment.recommendations).toContain(
      "Review missing-value treatment."
    );
  });

  it("does not label a profile with critical missingness as ready", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({ missing_count: 300, missing_pct: 25 })
    );

    expect(assessment.score).toBe(80);
    expect(assessment.level).toBe("caution");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({
        title: "High missing-value rate",
        severity: "critical",
      })
    );
    expect(assessment.recommendations).toContain(
      "Review missing-value treatment."
    );
  });

  it("reports duplicate records and lowers the readiness score", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({ duplicate_rows: 60 })
    );

    expect(assessment.score).toBe(90);
    expect(assessment.level).toBe("ready");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({
        title: "Duplicate records detected",
        severity: "warning",
      })
    );
  });

  it("identifies constant columns without treating them as modelling features", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({
        column_count: 3,
        columns: [
          numericalColumn(),
          categoricalColumn(),
          categoricalColumn("campus", {
            unique_count: 1,
            is_constant: true,
            top_categories: { Main: 600 },
          }),
        ],
        constant_columns: ["campus"],
      })
    );

    expect(assessment.score).toBe(97);
    expect(assessment.level).toBe("ready");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "Constant columns detected" })
    );
    expect(assessment.recommendations).toContain(
      "Review constant columns for exclusion."
    );
  });

  it("excludes identifier columns from usable modelling features", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({
        column_count: 2,
        identifier_candidates: ["student_id"],
        columns: [
          numericalColumn("student_id", {
            detected_sdtype: "id",
            is_identifier: true,
          }),
          categoricalColumn(),
        ],
      })
    );

    expect(assessment.level).toBe("ready");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "Potential identifiers detected" })
    );
    expect(assessment.recommendations).toContain(
      "Confirm direct identifier exclusions."
    );
    expect(
      assessment.modelRecommendations.find(
        (model) => model.model === "gaussian_copula"
      )?.suitability
    ).toBe("recommended");
  });

  it("classifies fewer than 10 records as not ready and recommends collecting data", () => {
    const assessment = assessDatasetReadiness(makeProfile({ row_count: 9 }));

    expect(assessment.level).toBe("not_ready");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({
        title: "Insufficient dataset size",
        severity: "critical",
      })
    );
    expect(assessment.recommendations).toContain(
      "Provide at least 10 records before attempting generation."
    );
    expect(
      assessment.modelRecommendations.every(
        (model) => model.suitability === "not_recommended"
      )
    ).toBe(true);
  });

  it("marks a profile with no usable modelling columns as not ready", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({
        column_count: 1,
        columns: [
          categoricalColumn("campus", {
            unique_count: 1,
            is_constant: true,
          }),
        ],
        constant_columns: ["campus"],
      })
    );

    expect(assessment.level).toBe("not_ready");
    expect(assessment.score).toBe(0);
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "No usable modelling columns" })
    );
    expect(
      assessment.modelRecommendations.every(
        (model) => model.suitability === "not_recommended"
      )
    ).toBe(true);
  });

  it("recommends Gaussian Copula for smaller datasets and cautions on deep models", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({ row_count: 100 })
    );

    expect(
      assessment.modelRecommendations.map((model) => [
        model.model,
        model.suitability,
      ])
    ).toEqual([
      ["gaussian_copula", "recommended"],
      ["ctgan", "caution"],
      ["tvae", "caution"],
    ]);
    expect(
      assessment.modelRecommendations
        .filter((model) => model.suitability === "caution")
        .every((model) => model.reason.includes("50–499 records"))
    ).toBe(true);
    expect(assessment.recommendations).toContain(
      "Compare results carefully, especially for deep-learning models."
    );
  });

  it("provides an actionable recommendation for sensitive attributes", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({ sensitive_candidates: ["health_status"] })
    );

    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "Potential sensitive attributes" })
    );
    expect(assessment.recommendations).toContain(
      "Review sensitive attribute selections before evaluating privacy risk."
    );
  });

  it("uses column flags when optional summary arrays are absent", () => {
    const profile = makeProfile({
      columns: [
        numericalColumn(),
        categoricalColumn("legacy_numeric", {
          has_invalid_numeric: true,
        }),
        categoricalColumn("constant_value", {
          unique_count: 1,
          is_constant: true,
        }),
      ],
    });
    const assessment = assessDatasetReadiness(profile);

    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "Constant columns detected" })
    );
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "Inconsistent numeric values" })
    );
    expect(assessment.recommendations).toContain(
      "Standardise inconsistent numeric columns."
    );
  });

  it("handles a profile with no column details as not ready", () => {
    const assessment = assessDatasetReadiness(
      makeProfile({
        column_count: 0,
        numerical_columns: [],
        categorical_columns: [],
        columns: [],
      })
    );

    expect(assessment.level).toBe("not_ready");
    expect(assessment.issues).toContainEqual(
      expect.objectContaining({ title: "No usable modelling columns" })
    );
  });
});
