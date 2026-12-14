"""Empirical privacy risk evaluation module.

IMPORTANT: All metrics in this module are empirical privacy-risk indicators,
NOT formal Differential Privacy (epsilon, delta) guarantees.

Student-specific column defaults (age, gender, programme, etc.) have been removed.
Privacy evaluation is now dataset-aware: quasi-identifiers and sensitive columns
must be passed explicitly.  When they are not provided, disclosure protection is
skipped and the result clearly states why.
"""

from typing import Any

import numpy as np
import pandas as pd
from sdmetrics.single_table import (
    DCRBaselineProtection,
    DisclosureProtection,
    NewRowSynthesis,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.synthetic_data.profiling import prepare_sdmetrics_inputs

# Privacy evaluation method version
PRIVACY_EVAL_VERSION = "2.0"

MIN_MIA_PER_CLASS = 15
CALIBRATION_FRACTION = 0.4


def _build_distance_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore"))]),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def compute_nn_distances_with_dim(
    reference_df: pd.DataFrame,
    query_df: pd.DataFrame,
) -> tuple[np.ndarray, int]:
    """Compute standardised Euclidean 1-NN distances from query_df to reference_df.

    Scaling and encoding are fitted strictly on reference_df so query records
    never influence preprocessing parameters.
    """
    ref_clean = reference_df.copy()
    qry_clean = query_df.copy()

    for c in list(ref_clean.columns):
        if pd.api.types.is_datetime64_any_dtype(ref_clean[c]):
            ref_dt = ref_clean[c].dt.tz_localize(None) if getattr(ref_clean[c].dt, "tz", None) else ref_clean[c]
            ref_clean[c] = (ref_dt - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
            if c in qry_clean.columns:
                q_series = (
                    qry_clean[c]
                    if pd.api.types.is_datetime64_any_dtype(qry_clean[c])
                    else pd.to_datetime(qry_clean[c], errors="coerce")
                )
                q_dt = q_series.dt.tz_localize(None) if getattr(q_series.dt, "tz", None) else q_series
                qry_clean[c] = (q_dt - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)

    num_cols = [
        c for c in ref_clean.columns
        if pd.api.types.is_numeric_dtype(ref_clean[c]) and not pd.api.types.is_bool_dtype(ref_clean[c])
    ]
    cat_cols = [c for c in ref_clean.columns if c not in num_cols]

    preprocessor = _build_distance_preprocessor(num_cols, cat_cols)
    for c in cat_cols:
        ref_clean[c] = ref_clean[c].astype(object).where(ref_clean[c].notna(), "MISSING").astype(str)
        qry_clean[c] = qry_clean[c].astype(object).where(qry_clean[c].notna(), "MISSING").astype(str)

    ref_mat = preprocessor.fit_transform(ref_clean)
    qry_mat = preprocessor.transform(qry_clean)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(ref_mat)
    distances, _ = nn.kneighbors(qry_mat)
    return distances.ravel(), int(ref_mat.shape[1])


def calibrate_mia_threshold(
    d_cal_member: np.ndarray,
    d_cal_non_member: np.ndarray,
) -> float:
    """Select attack distance threshold strictly from calibration distances.

    Maximises calibration TPR - FPR across candidate quantile thresholds,
    breaking ties toward the calibration median.
    """
    combined = np.concatenate([d_cal_member, d_cal_non_member])
    candidates = np.unique(np.quantile(combined, np.linspace(0.1, 0.9, 17)))
    best_tau = float(np.median(combined))
    best_score = -1.0

    for tau in candidates:
        tpr = float(np.mean(d_cal_member <= tau))
        fpr = float(np.mean(d_cal_non_member <= tau))
        diff = tpr - fpr
        if diff > best_score:
            best_score = diff
            best_tau = float(tau)
    return best_tau


def evaluate_membership_inference(
    member_df: pd.DataFrame,
    non_member_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    calibration_fraction: float = CALIBRATION_FRACTION,
    min_per_class: int = MIN_MIA_PER_CLASS,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Run a balanced, split-calibrated empirical Membership Inference Attack (MIA).

    Splits balanced member and non-member records into disjoint calibration and
    test sets.  The distance threshold is selected solely on the calibration set;
    ROC-AUC, precision, recall, TPR, FPR, and attack advantage are reported on
    the independent test set.

    Returns an explicit insufficient_sample status (with explanation) when there
    are not enough records to conduct a defensible attack.
    """
    common_cols = [
        c for c in member_df.columns if c in non_member_df.columns and c in synthetic_df.columns
    ]
    n_bal = min(len(member_df), len(non_member_df))
    if not common_cols or len(synthetic_df) < 5 or n_bal < min_per_class:
        return {
            "mia_status": "insufficient_sample",
            "mia_note": (
                f"Insufficient records for independent calibration and attack-test splits "
                f"(need >= {min_per_class} members and >= {min_per_class} non-members; "
                f"got {len(member_df)} members, {len(non_member_df)} non-members)."
            ),
            "mia_roc_auc": None,
            "mia_precision": None,
            "mia_recall": None,
            "mia_tpr": None,
            "mia_fpr": None,
            "mia_attack_advantage": None,
            "mia_threshold": None,
            "mia_calibration_size": 0,
            "mia_test_size": 0,
            "mia_sample_size": 0,
        }

    rng = np.random.default_rng(random_seed)
    m_perm = rng.permutation(len(member_df))[:n_bal]
    nm_perm = rng.permutation(len(non_member_df))[:n_bal]

    n_cal = max(4, int(round(n_bal * calibration_fraction)))
    n_cal = min(n_cal, n_bal - 5)
    n_test = n_bal - n_cal

    m_cal = member_df.iloc[m_perm[:n_cal]][common_cols]
    m_test = member_df.iloc[m_perm[n_cal:]][common_cols]
    nm_cal = non_member_df.iloc[nm_perm[:n_cal]][common_cols]
    nm_test = non_member_df.iloc[nm_perm[n_cal:]][common_cols]

    synth_clean = synthetic_df[common_cols]

    d_cal_m, _ = compute_nn_distances_with_dim(synth_clean, m_cal)
    d_cal_nm, _ = compute_nn_distances_with_dim(synth_clean, nm_cal)
    threshold = calibrate_mia_threshold(d_cal_m, d_cal_nm)

    d_test_m, _ = compute_nn_distances_with_dim(synth_clean, m_test)
    d_test_nm, _ = compute_nn_distances_with_dim(synth_clean, nm_test)

    y_true = np.concatenate([np.ones(n_test, dtype=int), np.zeros(n_test, dtype=int)])
    test_distances = np.concatenate([d_test_m, d_test_nm])
    test_scores = -test_distances
    y_pred = (test_distances <= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true, test_scores)) if len(np.unique(test_scores)) > 1 else 0.5
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    tpr = float(np.mean(y_pred[:n_test] == 1))
    fpr = float(np.mean(y_pred[n_test:] == 1))
    advantage = float(abs(tpr - fpr))

    return {
        "mia_status": "completed",
        "mia_note": (
            f"Balanced split-calibrated empirical MIA ({n_cal} per class calibration, "
            f"{n_test} per class independent test). Advantage = |TPR - FPR|. "
            "Baseline for random guessing: ROC-AUC=0.50, Advantage=0.00."
        ),
        "mia_roc_auc": round(roc_auc, 4),
        "mia_precision": round(precision, 4),
        "mia_recall": round(recall, 4),
        "mia_tpr": round(tpr, 4),
        "mia_fpr": round(fpr, 4),
        "mia_attack_advantage": round(advantage, 4),
        "mia_threshold": round(threshold, 4),
        "mia_calibration_size": int(2 * n_cal),
        "mia_test_size": int(2 * n_test),
        "mia_sample_size": int(2 * n_test),
    }


def classify_privacy_risk(
    dcr_baseline_protection: float | None,
    exact_duplicate_rate: float,
    near_duplicate_rate: float,
) -> str:
    """Assign a documented empirical DCR/duplicate band (not a formal DP guarantee)."""
    if exact_duplicate_rate > 0.01 or near_duplicate_rate > 0.05 or (
        dcr_baseline_protection is not None and dcr_baseline_protection < 0.15
    ):
        return "Elevated empirical proximity"
    if (dcr_baseline_protection is not None and dcr_baseline_protection < 0.35) or near_duplicate_rate > 0.01:
        return "Moderate empirical proximity"
    return "Low empirical proximity"


def evaluate_privacy_risk(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata_dict: dict,
    table_name: str = "student_records",
    known_columns: list[str] | None = None,
    sensitive_columns: list[str] | None = None,
    holdout_data: pd.DataFrame | None = None,
    near_duplicate_threshold: float = 0.05,
    random_seed: int = 42,
    reference_population_label: str = "member_training_split",
) -> dict[str, Any]:
    """Compute SDMetrics privacy indicators, nearest-neighbour DCR, duplicate rates,
    and empirical MIA.

    IMPORTANT CHANGE from v1: student-specific column defaults have been removed.
    `known_columns` (quasi-identifiers) and `sensitive_columns` must be passed
    explicitly.  When they are absent, DisclosureProtection is skipped and the
    result clearly states why — it does NOT fall back to student-specific names.

    Parameters
    ----------
    known_columns:
        Quasi-identifier columns for DisclosureProtection.  Must be present in
        real_data.  Pass an empty list to explicitly skip disclosure evaluation.
    sensitive_columns:
        Sensitive attribute columns for DisclosureProtection.
    """
    real_prep, synth_prep, prep_meta, holdout_prep = prepare_sdmetrics_inputs(
        real_data,
        synthetic_data,
        metadata_dict,
        table_name=table_name,
        holdout_data=holdout_data,
    )

    new_row_score = NewRowSynthesis.compute(
        real_data=real_prep,
        synthetic_data=synth_prep,
        metadata=prep_meta,
        table_name=table_name,
    )
    dcr_score = DCRBaselineProtection.compute(
        real_data=real_prep,
        synthetic_data=synth_prep,
        metadata=prep_meta,
        table_name=table_name,
    )

    # Disclosure protection — only when both quasi-identifiers and sensitive columns
    # are explicitly provided and present in the data.
    known_cols = [c for c in (known_columns or []) if c in real_prep.columns]
    sens_cols = [c for c in (sensitive_columns or []) if c in real_prep.columns]

    if known_cols and sens_cols:
        disclosure_score: float | None = float(
            DisclosureProtection.compute(
                real_data=real_prep,
                synthetic_data=synth_prep,
                known_column_names=known_cols,
                sensitive_column_names=sens_cols,
            )
        )
        disclosure_applicable = True
        disclosure_note = (
            f"Evaluated using quasi-identifiers={known_cols} and "
            f"sensitive_columns={sens_cols}."
        )
    else:
        disclosure_score = None
        disclosure_applicable = False
        if known_columns is None and sensitive_columns is None:
            disclosure_note = (
                "Disclosure protection not evaluated: no quasi-identifiers or sensitive "
                "columns were configured for this dataset. Configure them in Dataset Explorer."
            )
        elif not known_cols:
            disclosure_note = (
                "Disclosure protection not evaluated: configured quasi-identifier columns "
                f"{known_columns} are not present in the preprocessed dataset."
            )
        else:
            disclosure_note = (
                "Disclosure protection not evaluated: configured sensitive columns "
                f"{sensitive_columns} are not present in the preprocessed dataset."
            )

    # Nearest-neighbour DCR
    common_cols = [c for c in real_prep.columns if c in synth_prep.columns]
    nn_distances, n_encoded_features = compute_nn_distances_with_dim(
        real_prep[common_cols], synth_prep[common_cols]
    )
    exact_dup_rate = float(np.mean(nn_distances <= 1e-6))
    near_dup_rate = float(np.mean(nn_distances <= near_duplicate_threshold))

    # Membership inference
    if holdout_prep is not None:
        mia_results = evaluate_membership_inference(
            real_prep, holdout_prep, synth_prep, random_seed=random_seed
        )
    else:
        mia_results = {
            "mia_status": "insufficient_sample",
            "mia_note": "No independent non-member holdout split provided for membership inference evaluation.",
            "mia_roc_auc": None,
            "mia_precision": None,
            "mia_recall": None,
            "mia_tpr": None,
            "mia_fpr": None,
            "mia_attack_advantage": None,
            "mia_threshold": None,
            "mia_calibration_size": 0,
            "mia_test_size": 0,
            "mia_sample_size": 0,
        }

    dcr_val = round(float(dcr_score), 4)
    risk_band = classify_privacy_risk(dcr_val, exact_dup_rate, near_dup_rate)

    return {
        "eval_version": PRIVACY_EVAL_VERSION,
        "new_row_synthesis": round(float(new_row_score), 4),
        "dcr_baseline_protection": dcr_val,
        "disclosure_protection": round(disclosure_score, 4) if disclosure_score is not None else None,
        "disclosure_applicable": disclosure_applicable,
        "disclosure_note": disclosure_note,
        "dcr_mean": round(float(np.mean(nn_distances)), 4),
        "dcr_median": round(float(np.median(nn_distances)), 4),
        "dcr_min": round(float(np.min(nn_distances)), 4),
        "dcr_p05": round(float(np.percentile(nn_distances, 5)), 4),
        "dcr_p25": round(float(np.percentile(nn_distances, 25)), 4),
        "dcr_p75": round(float(np.percentile(nn_distances, 75)), 4),
        "n_encoded_features": n_encoded_features,
        "exact_duplicate_rate": round(exact_dup_rate, 4),
        "near_duplicate_rate": round(near_dup_rate, 4),
        "near_duplicate_threshold": near_duplicate_threshold,
        "membership_inference_risk": mia_results["mia_attack_advantage"],
        **mia_results,
        "privacy_risk_label": risk_band,
        "quasi_identifiers_used": known_cols,
        "sensitive_columns_used": sens_cols,
        "disclosure_protection_columns": {
            "quasi_identifiers": known_cols if disclosure_applicable else [],
            "sensitive_attributes": sens_cols if disclosure_applicable else [],
        },
        "reference_populations": {
            "dcr_and_new_row_synthesis": reference_population_label,
            "disclosure_protection": reference_population_label if disclosure_applicable else "unavailable",
            "mia": "disjoint_member_vs_holdout" if mia_results["mia_status"] == "completed" else "unavailable",
        },
        "threshold_documentation": (
            "Elevated proximity: exact_duplicate_rate > 1% OR near_duplicate_rate "
            f"(DCR <= {near_duplicate_threshold}) > 5% OR DCRBaselineProtection < 0.15. "
            "Moderate: DCRBaselineProtection < 0.35 or near_duplicate_rate > 1%. "
            "Standardised Euclidean distance scales with encoded feature dimensionality "
            "(n_encoded_features)."
        ),
        "is_formal_differential_privacy": False,
        "formal_dp_note": (
            "This evaluation uses empirical proximity metrics only. "
            "No formal Differential Privacy mechanism (epsilon, delta) has been applied."
        ),
    }
