"""Unit tests for empirical privacy evaluation, duplicate detection, and MIA."""

import numpy as np
import pandas as pd

from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.privacy_evaluation import (
    calibrate_mia_threshold,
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
    assert mia_leaky["mia_status"] == "completed"
    assert mia_leaky["mia_roc_auc"] is not None
    assert mia_leaky["mia_roc_auc"] > 0.8
    assert mia_leaky["mia_attack_advantage"] > 0.5
    assert 0.0 <= mia_leaky["mia_precision"] <= 1.0
    assert 0.0 <= mia_leaky["mia_recall"] <= 1.0
    assert 0.0 <= mia_leaky["mia_tpr"] <= 1.0
    assert 0.0 <= mia_leaky["mia_fpr"] <= 1.0
    assert mia_leaky["mia_calibration_size"] == 24
    assert mia_leaky["mia_test_size"] == 36


def test_membership_inference_insufficient_sample():
    df = generate_demo_data(number_of_students=24, random_seed=11).drop(columns=["student_id"])
    members = df.iloc[:12].reset_index(drop=True)
    non_members = df.iloc[12:].reset_index(drop=True)

    mia = evaluate_membership_inference(members, non_members, members.copy(), random_seed=42)
    assert mia["mia_status"] == "insufficient_sample"
    assert mia["mia_roc_auc"] is None
    assert mia["mia_attack_advantage"] is None
    assert mia["mia_precision"] is None
    assert mia["mia_recall"] is None
    assert mia["mia_calibration_size"] == 0
    assert mia["mia_test_size"] == 0


def test_mia_threshold_calibrated_independently_of_test_records():
    # Direct calibration test: members clustered around 0.1, non-members around 0.8
    cal_m = np.array([0.05, 0.10, 0.12, 0.15, 0.18])
    cal_nm = np.array([0.70, 0.75, 0.80, 0.85, 0.90])
    tau = calibrate_mia_threshold(cal_m, cal_nm)
    assert 0.15 <= tau <= 0.75

    # Perturbing ONLY the attack-test records must never alter mia_threshold
    df = generate_demo_data(number_of_students=60, random_seed=19).drop(columns=["student_id"])
    members = df.iloc[:30].reset_index(drop=True)
    non_members = df.iloc[30:].reset_index(drop=True)
    synth = members.copy()

    baseline = evaluate_membership_inference(members, non_members, synth, random_seed=42)

    rng = np.random.default_rng(42)
    m_perm = rng.permutation(30)
    nm_perm = rng.permutation(30)
    n_cal = max(4, int(round(30 * 0.4)))
    perturbed_members = members.copy()
    perturbed_non_members = non_members.copy()
    for col in perturbed_members.select_dtypes(include=[np.number]).columns:
        perturbed_members.loc[m_perm[n_cal:], col] = perturbed_members.loc[m_perm[n_cal:], col] + 50.0
        perturbed_non_members.loc[nm_perm[n_cal:], col] = perturbed_non_members.loc[nm_perm[n_cal:], col] + 50.0

    altered = evaluate_membership_inference(perturbed_members, perturbed_non_members, synth, random_seed=42)
    assert baseline["mia_threshold"] == altered["mia_threshold"]
    assert baseline["mia_roc_auc"] != altered["mia_roc_auc"]


def test_evaluate_privacy_risk_generic_dataset_returns_none_disclosure_when_unconfigured():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "feature_a": rng.normal(10, 2, size=50),
        "feature_b": rng.normal(20, 4, size=50),
        "segment": rng.choice(["X", "Y"], size=50),
    })
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    privacy = evaluate_privacy_risk(
        real_data=df.iloc[:30],
        synthetic_data=df.iloc[:30].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[30:],
    )
    assert privacy["disclosure_protection"] is None
    assert "reference_populations" in privacy
    assert "threshold_documentation" in privacy
