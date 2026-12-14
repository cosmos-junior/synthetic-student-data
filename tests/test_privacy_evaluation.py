"""Tests for empirical privacy evaluation: generic datasets, MIA, DCR, disclosure."""

import numpy as np
import pandas as pd
import pytest

from src.synthetic_data.generate_demo_data import generate_demo_data
from src.synthetic_data.privacy_evaluation import (
    PRIVACY_EVAL_VERSION,
    calibrate_mia_threshold,
    evaluate_membership_inference,
    evaluate_privacy_risk,
)
from src.synthetic_data.profiling import build_sdv_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _retail_df(n=60, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.integers(18, 70, size=n).astype(float),
        "region": rng.choice(["North", "South", "East", "West"], size=n),
        "segment": rng.choice(["Premium", "Standard", "Budget"], size=n),
        "spend": rng.uniform(10, 500, size=n).round(2),
        "category": rng.choice(["Electronics", "Clothing", "Food"], size=n),
    })


def _student_df(n=60, seed=0):
    return generate_demo_data(number_of_students=n, random_seed=seed).drop(columns=["student_id"])


# ---------------------------------------------------------------------------
# Eval version
# ---------------------------------------------------------------------------

def test_privacy_eval_version_present():
    df = _student_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[40:],
    )
    assert result["eval_version"] == PRIVACY_EVAL_VERSION


# ---------------------------------------------------------------------------
# Generic dataset — no hardcoded student columns
# ---------------------------------------------------------------------------

def test_generic_retail_dataset_no_disclosure_when_columns_not_provided():
    """Generic dataset without quasi-identifiers/sensitive columns must return
    disclosure_protection=None and disclosure_applicable=False, not attempt
    student-specific column names."""
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[40:],
        # No known_columns or sensitive_columns passed
    )
    assert result["disclosure_protection"] is None
    assert result["disclosure_applicable"] is False
    assert result["disclosure_protection_columns"] == {
        "quasi_identifiers": [],
        "sensitive_attributes": [],
    }
    assert "Configure" in result["disclosure_note"] or "not evaluated" in result["disclosure_note"]
    assert result["is_formal_differential_privacy"] is False


def test_generic_retail_dataset_disclosure_when_columns_provided():
    """When quasi-identifiers and sensitive columns are explicitly provided,
    disclosure protection must be computed."""
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[40:],
        known_columns=["age", "region"],
        sensitive_columns=["spend"],
    )
    assert result["disclosure_applicable"] is True
    assert result["disclosure_protection"] is not None
    assert isinstance(result["disclosure_protection"], float)
    assert result["quasi_identifiers_used"] == ["age", "region"]
    assert result["sensitive_columns_used"] == ["spend"]
    assert result["disclosure_protection_columns"] == {
        "quasi_identifiers": ["age", "region"],
        "sensitive_attributes": ["spend"],
    }


def test_generic_dataset_with_no_sensitive_columns_skips_disclosure():
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        known_columns=["age", "region"],
        sensitive_columns=[],  # explicitly empty
    )
    assert result["disclosure_protection"] is None
    assert result["disclosure_applicable"] is False


def test_student_dataset_with_explicit_columns_computes_disclosure():
    df = _student_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[40:],
        known_columns=["age", "gender", "programme", "year_of_study"],
        sensitive_columns=["grade", "academic_status"],
    )
    assert result["disclosure_applicable"] is True
    assert result["disclosure_protection"] is not None


# ---------------------------------------------------------------------------
# DCR and duplicate detection
# ---------------------------------------------------------------------------

def test_exact_duplicate_detection_flags_copied_rows():
    df = _student_df(n=40)
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:30],
        synthetic_data=df.iloc[:15].copy(),  # exact copies of real rows
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[30:],
    )
    assert result["exact_duplicate_rate"] == 1.0
    assert result["near_duplicate_rate"] == 1.0
    assert "Elevated" in result["privacy_risk_label"]
    assert result["is_formal_differential_privacy"] is False


def test_dcr_distribution_fields_present():
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
    )
    for field in ["dcr_mean", "dcr_median", "dcr_min", "dcr_p05", "dcr_p25", "dcr_p75"]:
        assert field in result, f"Missing DCR field: {field}"
    assert result["n_encoded_features"] > 0


def test_near_duplicate_threshold_documented():
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        near_duplicate_threshold=0.10,
    )
    assert result["near_duplicate_threshold"] == 0.10
    assert "threshold_documentation" in result


# ---------------------------------------------------------------------------
# Membership inference
# ---------------------------------------------------------------------------

def test_membership_inference_distinguishes_copied_members():
    df = _student_df(n=60)
    members = df.iloc[:30].reset_index(drop=True)
    non_members = df.iloc[30:].reset_index(drop=True)
    mia = evaluate_membership_inference(members, non_members, members.copy(), random_seed=42)
    assert mia["mia_status"] == "completed"
    assert mia["mia_roc_auc"] > 0.8
    assert mia["mia_attack_advantage"] > 0.5


def test_membership_inference_insufficient_sample_returns_none_not_zero():
    """Insufficient sample must return None values, not artificial low-risk scores."""
    df = _student_df(n=24)
    members = df.iloc[:12].reset_index(drop=True)
    non_members = df.iloc[12:].reset_index(drop=True)
    mia = evaluate_membership_inference(members, non_members, members.copy(), random_seed=42)
    assert mia["mia_status"] == "insufficient_sample"
    assert mia["mia_roc_auc"] is None
    assert mia["mia_attack_advantage"] is None
    assert mia["mia_calibration_size"] == 0
    assert mia["mia_test_size"] == 0
    assert "insufficient" in mia["mia_note"].lower()


def test_mia_threshold_calibrated_independently_of_test_records():
    cal_m = np.array([0.05, 0.10, 0.12, 0.15, 0.18])
    cal_nm = np.array([0.70, 0.75, 0.80, 0.85, 0.90])
    tau = calibrate_mia_threshold(cal_m, cal_nm)
    assert 0.15 <= tau <= 0.75

    df = _student_df(n=60)
    members = df.iloc[:30].reset_index(drop=True)
    non_members = df.iloc[30:].reset_index(drop=True)
    synth = members.copy()

    baseline = evaluate_membership_inference(members, non_members, synth, random_seed=42)

    rng = np.random.default_rng(42)
    m_perm = rng.permutation(30)
    nm_perm = rng.permutation(30)
    n_cal = max(4, int(round(30 * 0.4)))
    perturbed_m = members.copy()
    perturbed_nm = non_members.copy()
    for col in perturbed_m.select_dtypes(include=[np.number]).columns:
        perturbed_m.loc[m_perm[n_cal:], col] += 50.0
        perturbed_nm.loc[nm_perm[n_cal:], col] += 50.0

    altered = evaluate_membership_inference(perturbed_m, perturbed_nm, synth, random_seed=42)
    assert baseline["mia_threshold"] == altered["mia_threshold"]
    assert baseline["mia_roc_auc"] != altered["mia_roc_auc"]


# ---------------------------------------------------------------------------
# Formal DP flag
# ---------------------------------------------------------------------------

def test_formal_dp_always_false():
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
    )
    assert result["is_formal_differential_privacy"] is False
    assert "formal_dp_note" in result


# ---------------------------------------------------------------------------
# Reference populations documented
# ---------------------------------------------------------------------------

def test_reference_populations_documented():
    df = _retail_df()
    meta = build_sdv_metadata(df, table_name="records").to_dict()
    result = evaluate_privacy_risk(
        real_data=df.iloc[:40],
        synthetic_data=df.iloc[:40].copy(),
        metadata_dict=meta,
        table_name="records",
        holdout_data=df.iloc[40:],
    )
    assert "reference_populations" in result
    assert "dcr_and_new_row_synthesis" in result["reference_populations"]
