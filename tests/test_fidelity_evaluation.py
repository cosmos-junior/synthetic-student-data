"""Tests for fidelity evaluation: N/A handling, numerical, categorical, mixed, edge cases."""

import numpy as np
import pandas as pd
import pytest

from src.synthetic_data.fidelity_evaluation import (
    FIDELITY_EVAL_VERSION,
    compute_categorical_and_rare_preservation,
    compute_correlation_mae,
    compute_missing_value_similarity,
    compute_numerical_fidelity_details,
    evaluate_statistical_fidelity,
)
from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.profiling import build_sdv_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _num_df(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "a": rng.normal(50, 10, n),
        "b": rng.normal(20, 5, n),
        "c": rng.uniform(0, 100, n),
    })


def _cat_df(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "colour": rng.choice(["red", "blue", "green"], size=n),
        "size": rng.choice(["S", "M", "L", "XL"], size=n),
    })


# ---------------------------------------------------------------------------
# Numerical fidelity
# ---------------------------------------------------------------------------

class TestNumericalFidelity:
    def test_identical_data_gives_zero_wasserstein(self):
        df = _num_df()
        details, w_mean = compute_numerical_fidelity_details(df, df.copy())
        assert w_mean == 0.0
        for col_info in details.values():
            assert col_info["applicable"] is True
            assert col_info["wasserstein_norm"] == 0.0

    def test_returns_iqr_and_quantiles(self):
        df = _num_df()
        details, _ = compute_numerical_fidelity_details(df, df.copy())
        col = details["a"]
        assert "real_iqr" in col
        assert "real_q25" in col
        assert "real_q50" in col
        assert "real_q75" in col
        assert col["real_iqr"] == pytest.approx(col["real_q75"] - col["real_q25"], abs=1e-4)

    def test_constant_column_does_not_raise(self):
        df = pd.DataFrame({"x": [5.0] * 30, "y": np.random.default_rng(1).normal(0, 1, 30)})
        details, w_mean = compute_numerical_fidelity_details(df, df.copy())
        assert details["x"]["is_constant_real"] is True
        assert w_mean is not None  # y still contributes

    def test_empty_after_nan_removal_marks_not_applicable(self):
        df = pd.DataFrame({"x": [np.nan] * 20, "y": np.random.default_rng(2).normal(0, 1, 20)})
        details, _ = compute_numerical_fidelity_details(df, df.copy())
        assert details["x"]["applicable"] is False

    def test_infinite_values_handled_without_error(self):
        df = pd.DataFrame({"x": [1.0, 2.0, np.inf, 4.0, 5.0] * 8})
        details, w_mean = compute_numerical_fidelity_details(df, df.copy())
        # inf values are dropped; remaining values should compute cleanly
        assert details["x"]["applicable"] is True

    def test_no_numerical_columns_returns_none_wasserstein(self):
        df = pd.DataFrame({"cat": ["a", "b", "c"] * 10})
        details, w_mean = compute_numerical_fidelity_details(df, df.copy())
        assert w_mean is None
        assert details == {}


# ---------------------------------------------------------------------------
# Categorical fidelity
# ---------------------------------------------------------------------------

class TestCategoricalFidelity:
    def test_identical_data_gives_perfect_tv(self):
        df = _cat_df()
        details, rare = compute_categorical_and_rare_preservation(df, df.copy())
        for col_info in details.values():
            assert col_info["tv_complement"] == 1.0

    def test_no_rare_categories_returns_none_not_one(self):
        """When no rare categories exist, overall rare preservation must be None, not 1.0."""
        # All categories appear frequently (> 5%)
        df = pd.DataFrame({"x": ["A"] * 25 + ["B"] * 25})
        details, rare = compute_categorical_and_rare_preservation(df, df.copy())
        assert rare is None, "Must return None when no rare categories exist, not a false perfect score"
        assert details["x"]["rare_applicable"] is False

    def test_rare_category_preserved_correctly(self):
        # "rare" appears only once in 40 rows (2.5% < 5%)
        real = pd.DataFrame({"x": ["A"] * 20 + ["B"] * 19 + ["rare"]})
        synth = pd.DataFrame({"x": ["A"] * 20 + ["B"] * 19 + ["rare"]})
        _, rare = compute_categorical_and_rare_preservation(real, synth)
        assert rare == 1.0

    def test_rare_category_missing_from_synthetic(self):
        real = pd.DataFrame({"x": ["A"] * 20 + ["B"] * 19 + ["rare"]})
        synth = pd.DataFrame({"x": ["A"] * 25 + ["B"] * 15})
        details, rare = compute_categorical_and_rare_preservation(real, synth)
        assert rare == 0.0
        assert "rare" in details["x"]["missing_from_synthetic"]

    def test_novel_categories_in_synthetic_detected(self):
        real = pd.DataFrame({"x": ["A"] * 20 + ["B"] * 20})
        synth = pd.DataFrame({"x": ["A"] * 20 + ["NOVEL"] * 20})
        details, _ = compute_categorical_and_rare_preservation(real, synth)
        assert "NOVEL" in details["x"]["novel_in_synthetic"]

    def test_no_categorical_columns_returns_empty(self):
        df = _num_df()
        details, rare = compute_categorical_and_rare_preservation(df, df.copy())
        assert details == {}
        assert rare is None


# ---------------------------------------------------------------------------
# Correlation MAE
# ---------------------------------------------------------------------------

class TestCorrelationMAE:
    def test_fewer_than_two_numerical_columns_not_applicable(self):
        df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        result = compute_correlation_mae(df, df.copy())
        assert result["applicable"] is False
        assert result["pearson_mae"] is None
        assert result["spearman_mae"] is None
        assert "fewer_than_2" in result["reason"]

    def test_identical_data_gives_zero_mae(self):
        df = _num_df()
        result = compute_correlation_mae(df, df.copy())
        assert result["applicable"] is True
        assert result["pearson_mae"] == 0.0

    def test_spearman_mae_computed_when_applicable(self):
        df = _num_df()
        result = compute_correlation_mae(df, df.copy())
        assert result["spearman_mae"] is not None
        assert result["spearman_mae"] == pytest.approx(0.0, abs=1e-4)

    def test_constant_column_excluded_from_correlation(self):
        df = pd.DataFrame({
            "x": [1.0] * 30,  # constant — zero variance
            "y": np.random.default_rng(3).normal(0, 1, 30),
            "z": np.random.default_rng(4).normal(5, 2, 30),
        })
        result = compute_correlation_mae(df, df.copy())
        # x is excluded (zero variance), y and z remain
        assert result["applicable"] is True
        assert result["n_columns"] == 2


# ---------------------------------------------------------------------------
# Missing value similarity
# ---------------------------------------------------------------------------

class TestMissingValueSimilarity:
    def test_no_missing_values_gives_similarity_one(self):
        df = _num_df()
        result = compute_missing_value_similarity(df, df.copy())
        assert result["applicable"] is True
        assert result["overall_similarity"] == 1.0

    def test_different_missing_patterns_detected(self):
        real = pd.DataFrame({"x": [1.0, np.nan, 3.0, 4.0, 5.0] * 8})
        synth = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0] * 8})
        result = compute_missing_value_similarity(real, synth)
        assert result["overall_similarity"] < 1.0
        assert result["per_column"]["x"]["abs_difference_pct"] > 0

    def test_per_column_breakdown_present(self):
        df = _num_df()
        result = compute_missing_value_similarity(df, df.copy())
        for col in df.columns:
            assert col in result["per_column"]
            assert "real_missing_pct" in result["per_column"][col]
            assert "synth_missing_pct" in result["per_column"][col]

    def test_no_common_columns_not_applicable(self):
        real = pd.DataFrame({"a": [1, 2, 3]})
        synth = pd.DataFrame({"b": [1, 2, 3]})
        result = compute_missing_value_similarity(real, synth)
        assert result["applicable"] is False


# ---------------------------------------------------------------------------
# Top-level evaluate_statistical_fidelity
# ---------------------------------------------------------------------------

class TestEvaluateStatisticalFidelity:
    def test_eval_version_present(self):
        df = generate_demo_data(number_of_students=40, random_seed=42).drop(columns=["student_id"])
        meta = build_sdv_metadata(df, table_name="records").to_dict()
        result = evaluate_statistical_fidelity(df.iloc[:30], df.iloc[:30].copy(), meta, table_name="records")
        assert result["eval_version"] == FIDELITY_EVAL_VERSION

    def test_identical_data_high_quality(self):
        df = generate_demo_data(number_of_students=60, random_seed=42).drop(columns=["student_id"])
        meta = build_sdv_metadata(df, table_name="records").to_dict()
        result = evaluate_statistical_fidelity(df.iloc[:40], df.iloc[:40].copy(), meta, table_name="records")
        assert result["quality_overall"] >= 0.99
        assert result["wasserstein_mean"] == 0.0
        assert result["correlation_mae"] == 0.0
        assert result["missing_value_similarity"] == 1.0

    def test_purely_categorical_dataset_wasserstein_not_applicable(self):
        df = pd.DataFrame({
            "colour": ["red", "blue", "green"] * 20,
            "size": ["S", "M", "L"] * 20,
        })
        meta = build_sdv_metadata(df, table_name="records").to_dict()
        result = evaluate_statistical_fidelity(df, df.copy(), meta, table_name="records")
        assert result["wasserstein_mean"] is None
        assert result["wasserstein_applicable"] is False
        assert result["correlation_mae"] is None
        assert result["correlation_details"]["applicable"] is False

    def test_no_rare_categories_returns_none_not_one(self):
        """Regression: rare_category_preservation must be None, not 1.0, when no rare cats exist."""
        df = pd.DataFrame({
            "x": np.random.default_rng(5).normal(0, 1, 60),
            "cat": ["A"] * 30 + ["B"] * 30,  # both > 5% — no rare categories
        })
        meta = build_sdv_metadata(df, table_name="records").to_dict()
        result = evaluate_statistical_fidelity(df, df.copy(), meta, table_name="records")
        assert result["rare_category_preservation"] is None
        assert result["rare_category_applicable"] is False

    def test_mixed_dataset_all_metrics_present(self):
        df = generate_demo_data(number_of_students=60, random_seed=7).drop(columns=["student_id"])
        meta = build_sdv_metadata(df, table_name="records").to_dict()
        result = evaluate_statistical_fidelity(df.iloc[:40], df.iloc[:40].copy(), meta, table_name="records")
        assert "numerical_details" in result
        assert "categorical_details" in result
        assert "missing_value_details" in result
        assert "correlation_details" in result
        assert result["wasserstein_applicable"] is True
        assert result["correlation_details"]["applicable"] is True

    def test_dataset_with_missing_values(self):
        df = generate_demo_data(number_of_students=60, random_seed=9).drop(columns=["student_id"])
        df_missing = df.copy()
        df_missing.loc[df_missing.sample(10, random_state=0).index, "attendance_percentage"] = np.nan
        meta = build_sdv_metadata(df.iloc[:40], table_name="records").to_dict()
        result = evaluate_statistical_fidelity(df_missing.iloc[:40], df.iloc[:40].copy(), meta, table_name="records")
        assert result["missing_value_similarity"] < 1.0

    def test_datetime_columns_evaluate_cleanly(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d")
        df = pd.DataFrame({
            "event_date": dates,
            "amount": [float(i * 10) for i in range(60)],
            "category": ["A" if i % 2 == 0 else "B" for i in range(60)],
        })
        meta = build_sdv_metadata(df, table_name="records",
                                   column_overrides={"event_date": "datetime"}).to_dict()
        result = evaluate_statistical_fidelity(df.iloc[:40], df.iloc[:40].copy(), meta, table_name="records")
        assert result["quality_overall"] >= 0.99
        assert result["data_validity"] == 1.0
