"""Unit tests for modular statistical fidelity evaluation."""

import pandas as pd

from src.synthetic_data.fidelity_evaluation import evaluate_statistical_fidelity
from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.privacy_evaluation import evaluate_privacy_risk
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


def test_datetime_columns_evaluate_cleanly_for_fidelity_and_privacy():
    dates = pd.date_range("2025-01-01", periods=60, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "transaction_date": dates,
        "amount": [100.0 + (i % 15) * 10.5 for i in range(60)],
        "channel": ["web" if i % 2 == 0 else "store" for i in range(60)],
    })
    meta = build_sdv_metadata(df, table_name="records", column_overrides={"transaction_date": "datetime"}).to_dict()
    assert meta["tables"]["records"]["columns"]["transaction_date"]["datetime_format"] == "%Y-%m-%d"

    # Strip datetime_format in copy passed to evaluation to confirm defensive coercion works too
    meta_without_fmt = {
        "tables": {
            "records": {
                "columns": {
                    "transaction_date": {"sdtype": "datetime"},
                    "amount": {"sdtype": "numerical"},
                    "channel": {"sdtype": "categorical"},
                }
            }
        },
        "relationships": [],
        "METADATA_SPEC_VERSION": "V2",
    }

    fidelity = evaluate_statistical_fidelity(df.iloc[:40], df.iloc[:40], meta_without_fmt, table_name="records")
    assert fidelity["quality_overall"] >= 0.99
    assert fidelity["data_validity"] == 1.0

    privacy = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40],
        metadata_dict=meta_without_fmt,
        table_name="records",
        holdout_data=df.iloc[40:],
    )
    assert privacy["new_row_synthesis"] == 0.0 or privacy["new_row_synthesis"] is not None
    assert privacy["mia_status"] == "completed"
