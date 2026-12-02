"""Unit tests for modular statistical fidelity evaluation."""

import pandas as pd

from src.synthetic_data.fidelity_evaluation import evaluate_statistical_fidelity
from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.profiling import build_sdv_metadata


def test_fidelity_evaluation_reports_quantiles_rare_categories_and_missing_similarity():
    df = generate_demo_data(number_of_students=60, random_seed=42).drop(columns=["student_id"])
    meta = build_sdv_metadata(df, table_name="records").to_dict()

    real_df = df.iloc[:40].copy()
    synth_df = df.iloc[:40].copy()
    result = evaluate_statistical_fidelity(real_df, synth_df, meta, table_name="records")

    assert result["quality_overall"] >= 0.99
    assert result["wasserstein_mean"] == 0.0
    assert result["correlation_mae"] == 0.0
    assert result["missing_value_similarity"] == 1.0
    assert result["rare_category_preservation"] == 1.0
    assert "age" in result["numerical_details"]
    assert "real_q25" in result["numerical_details"]["age"]
    assert "programme" in result["categorical_details"]
