"""Unit tests for empirical privacy evaluation, duplicate detection, and MIA."""

import pandas as pd

from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.privacy_evaluation import (
    evaluate_membership_inference,
    evaluate_privacy_risk,
)
from src.synthetic_data.profiling import build_sdv_metadata


def test_exact_duplicate_detection_flags_copied_rows():
    df = generate_demo_data(number_of_students=40, random_seed=42).drop(columns=["student_id"])
    meta = build_sdv_metadata(df, table_name="records").to_dict()

    privacy = evaluate_privacy_risk(
        real_data=df.iloc[:30],
        synthetic_data=df.iloc[:15].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[30:],
    )

    assert privacy["exact_duplicate_rate"] == 1.0
    assert privacy["near_duplicate_rate"] == 1.0
    assert privacy["is_formal_differential_privacy"] is False
    assert "Elevated" in privacy["privacy_risk_label"]
    assert privacy["n_encoded_features"] > 0


def test_membership_inference_distinguishes_copied_members_from_holdout():
    df = generate_demo_data(number_of_students=60, random_seed=7).drop(columns=["student_id"])
    members = df.iloc[:30].reset_index(drop=True)
    non_members = df.iloc[30:].reset_index(drop=True)

    # Synthetic data identical to members -> high MIA ROC-AUC and attack advantage
    mia_leaky = evaluate_membership_inference(members, non_members, members.copy(), random_seed=42)
    assert mia_leaky["mia_roc_auc"] is not None
    assert mia_leaky["mia_roc_auc"] > 0.8
    assert mia_leaky["mia_attack_advantage"] > 0.5
    assert 0.0 <= mia_leaky["mia_precision"] <= 1.0
    assert 0.0 <= mia_leaky["mia_recall"] <= 1.0
