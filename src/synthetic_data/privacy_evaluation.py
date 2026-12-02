"""Empirical privacy risk evaluation module.

Note: All metrics in this module are empirical privacy-risk indicators,
NOT formal Differential Privacy (epsilon, delta) guarantees.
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


QUASI_IDENTIFIERS = ["age", "gender", "programme", "year_of_study"]
SENSITIVE_COLUMNS = ["grade", "academic_status"]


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
    """Compute standardized Euclidean 1-NN distances from query_df to reference_df and encoded dimension."""
    num_cols = [
        c for c in reference_df.columns
        if pd.api.types.is_numeric_dtype(reference_df[c]) and not pd.api.types.is_bool_dtype(reference_df[c])
    ]
    cat_cols = [c for c in reference_df.columns if c not in num_cols]

    preprocessor = _build_distance_preprocessor(num_cols, cat_cols)
    ref_clean = reference_df.copy()
    qry_clean = query_df.copy()
    for c in cat_cols:
        ref_clean[c] = ref_clean[c].astype(object).where(ref_clean[c].notna(), "MISSING").astype(str)
        qry_clean[c] = qry_clean[c].astype(object).where(qry_clean[c].notna(), "MISSING").astype(str)

    ref_mat = preprocessor.fit_transform(ref_clean)
    qry_mat = preprocessor.transform(qry_clean)
    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(ref_mat)
    distances, _ = nn.kneighbors(qry_mat)
    return distances.ravel(), int(ref_mat.shape[1])


def evaluate_membership_inference(
    member_df: pd.DataFrame,
    non_member_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    random_seed: int = 42,
) -> dict[str, float | int | None]:
    """Run a balanced empirical Membership Inference Attack (MIA) using distance-to-synthetic-record.

    Members (label=1) are records used to train the synthesizer; non-members (label=0) are
    held-out records from the same distribution. Attackers score records by -DCR(record, synthetic).
    """
    common_cols = [
        c for c in member_df.columns if c in non_member_df.columns and c in synthetic_df.columns
    ]
    n_eval = min(len(member_df), len(non_member_df))
    if not common_cols or n_eval < 5 or len(synthetic_df) < 5:
        return {
            "mia_roc_auc": None,
            "mia_precision": None,
            "mia_recall": None,
            "mia_attack_advantage": None,
            "mia_sample_size": int(n_eval),
        }

    rng = np.random.default_rng(random_seed)
    m_idx = rng.choice(len(member_df), size=n_eval, replace=False)
    nm_idx = rng.choice(len(non_member_df), size=n_eval, replace=False)

    m_sample = member_df.iloc[m_idx][common_cols]
    nm_sample = non_member_df.iloc[nm_idx][common_cols]
    synth_clean = synthetic_df[common_cols]

    d_member, _ = compute_nn_distances_with_dim(synth_clean, m_sample)
    d_non_member, _ = compute_nn_distances_with_dim(synth_clean, nm_sample)

    y_true = np.concatenate([np.ones(n_eval, dtype=int), np.zeros(n_eval, dtype=int)])
    distances = np.concatenate([d_member, d_non_member])
    scores = -distances

    # Calibrate threshold at median distance of combined evaluation sample
    threshold = float(np.median(distances))
    y_pred = (distances <= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(scores)) > 1 else 0.5
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    tpr = float(np.mean(y_pred[:n_eval] == 1))
    fpr = float(np.mean(y_pred[n_eval:] == 1))
    advantage = float(abs(tpr - fpr))

    return {
        "mia_roc_auc": round(roc_auc, 4),
        "mia_precision": round(precision, 4),
        "mia_recall": round(recall, 4),
        "mia_attack_advantage": round(advantage, 4),
        "mia_sample_size": int(n_eval),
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
        return "Elevated observed risk (empirical)"
    if (dcr_baseline_protection is not None and dcr_baseline_protection < 0.35) or near_duplicate_rate > 0.01:
        return "Moderate observed risk (empirical)"
    return "Low observed risk (empirical)"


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
) -> dict[str, Any]:
    """Compute SDMetrics privacy indicators, nearest-neighbor DCR, duplicate rates, and empirical MIA."""

    new_row_score = NewRowSynthesis.compute(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata_dict,
        table_name=table_name,
    )
    dcr_score = DCRBaselineProtection.compute(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata_dict,
        table_name=table_name,
    )

    known_cols = [c for c in (known_columns or QUASI_IDENTIFIERS) if c in real_data.columns]
    sens_cols = [c for c in (sensitive_columns or SENSITIVE_COLUMNS) if c in real_data.columns]
    if known_cols and sens_cols:
        disclosure_score = float(
            DisclosureProtection.compute(
                real_data=real_data,
                synthetic_data=synthetic_data,
                known_column_names=known_cols,
                sensitive_column_names=sens_cols,
            )
        )
    else:
        disclosure_score = None

    common_cols = [c for c in real_data.columns if c in synthetic_data.columns]
    nn_distances, n_encoded_features = compute_nn_distances_with_dim(
        real_data[common_cols], synthetic_data[common_cols]
    )
    exact_dup_rate = float(np.mean(nn_distances <= 1e-6))
    near_dup_rate = float(np.mean(nn_distances <= near_duplicate_threshold))

    mia_results: dict[str, float | int | None] = {
        "mia_roc_auc": None,
        "mia_precision": None,
        "mia_recall": None,
        "mia_attack_advantage": None,
        "mia_sample_size": 0,
    }
    if holdout_data is not None and len(holdout_data) >= 5:
        mia_results = evaluate_membership_inference(
            real_data, holdout_data, synthetic_data, random_seed=random_seed
        )

    dcr_val = round(float(dcr_score), 4)
    risk_band = classify_privacy_risk(dcr_val, exact_dup_rate, near_dup_rate)

    return {
        "new_row_synthesis": round(float(new_row_score), 4),
        "dcr_baseline_protection": dcr_val,
        "disclosure_protection": round(disclosure_score, 4) if disclosure_score is not None else None,
        "dcr_mean": round(float(np.mean(nn_distances)), 4),
        "dcr_median": round(float(np.median(nn_distances)), 4),
        "dcr_min": round(float(np.min(nn_distances)), 4),
        "dcr_p05": round(float(np.percentile(nn_distances, 5)), 4),
        "n_encoded_features": n_encoded_features,
        "exact_duplicate_rate": round(exact_dup_rate, 4),
        "near_duplicate_rate": round(near_dup_rate, 4),
        "near_duplicate_threshold": near_duplicate_threshold,
        "membership_inference_risk": mia_results["mia_attack_advantage"],
        **mia_results,
        "privacy_risk_label": risk_band,
        "is_formal_differential_privacy": False,
    }
