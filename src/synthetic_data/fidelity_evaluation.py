"""Modular statistical fidelity evaluation using SDMetrics and distribution comparisons.

Every metric returns an explicit `applicable` flag.
When a metric cannot be computed (e.g. fewer than 2 numerical columns for correlation MAE,
no rare categories for rare-category preservation), the value is returned as None and
applicable is set to False.  The frontend must display N/A for None values.
"""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance
from sdmetrics.reports import DiagnosticReport, QualityReport

from src.synthetic_data.profiling import prepare_sdmetrics_inputs

# Evaluation method version — increment when methodology changes so older results
# can be distinguished from newer ones in stored evaluation_json.
FIDELITY_EVAL_VERSION = "2.0"


# ---------------------------------------------------------------------------
# Numerical fidelity
# ---------------------------------------------------------------------------

def compute_numerical_fidelity_details(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
) -> tuple[dict[str, dict[str, float | None]], float | None]:
    """Compare numerical distributions per column.

    Returns per-column stats dict and mean normalised Wasserstein distance.
    Returns (empty_dict, None) when no valid numerical columns exist.
    Handles constant columns, zero-variance, missing values and infinite values
    without raising or returning misleading scores.
    """
    num_cols = [
        c for c in real_data.columns
        if c in synthetic_data.columns
        and pd.api.types.is_numeric_dtype(real_data[c])
        and not pd.api.types.is_bool_dtype(real_data[c])
        and pd.api.types.is_numeric_dtype(synthetic_data[c])
    ]
    details: dict[str, dict[str, float | None]] = {}
    w_dists: list[float] = []

    for col in num_cols:
        r = real_data[col].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
        s = synthetic_data[col].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
        if r.empty or s.empty:
            details[col] = {"applicable": False, "reason": "empty_after_cleaning"}
            continue

        r_min, r_max = float(r.min()), float(r.max())
        span = max(r_max - r_min, 1e-9)  # avoid division by zero on constant columns

        w_raw = float(wasserstein_distance(r.to_numpy(), s.to_numpy()))
        w_norm = w_raw / span
        w_dists.append(w_norm)

        q1_r, q3_r = float(r.quantile(0.25)), float(r.quantile(0.75))
        iqr_r = q3_r - q1_r

        details[col] = {
            "applicable": True,
            "real_mean": round(float(r.mean()), 4),
            "synth_mean": round(float(s.mean()), 4),
            "real_median": round(float(r.median()), 4),
            "synth_median": round(float(s.median()), 4),
            "real_std": round(float(r.std()), 4) if len(r) > 1 else 0.0,
            "synth_std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
            "real_min": round(r_min, 4),
            "synth_min": round(float(s.min()), 4),
            "real_max": round(r_max, 4),
            "synth_max": round(float(s.max()), 4),
            "real_q25": round(q1_r, 4),
            "synth_q25": round(float(s.quantile(0.25)), 4),
            "real_q50": round(float(r.quantile(0.50)), 4),
            "synth_q50": round(float(s.quantile(0.50)), 4),
            "real_q75": round(q3_r, 4),
            "synth_q75": round(float(s.quantile(0.75)), 4),
            "real_iqr": round(iqr_r, 4),
            "synth_iqr": round(float(s.quantile(0.75) - s.quantile(0.25)), 4),
            "wasserstein_norm": round(w_norm, 4),
            "is_constant_real": bool(r.nunique() <= 1),
        }

    w_mean = round(float(np.mean(w_dists)), 4) if w_dists else None
    return details, w_mean


# ---------------------------------------------------------------------------
# Categorical fidelity
# ---------------------------------------------------------------------------

def compute_categorical_and_rare_preservation(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    rare_threshold: float = 0.05,
) -> tuple[dict[str, dict[str, Any]], float | None]:
    """Compare categorical distributions and measure rare-category preservation.

    Returns (details_dict, overall_rare_preservation_or_None).
    Returns None for overall rare preservation when NO column has any rare categories
    — this is explicitly not-applicable, not a perfect score.
    """
    cat_cols = [
        c for c in real_data.columns
        if c in synthetic_data.columns
        and not pd.api.types.is_datetime64_any_dtype(real_data[c])
        and (
            not pd.api.types.is_numeric_dtype(real_data[c])
            or pd.api.types.is_bool_dtype(real_data[c])
        )
    ]
    details: dict[str, dict[str, Any]] = {}
    rare_scores: list[float] = []

    for col in cat_cols:
        r_counts = real_data[col].dropna().astype(str).value_counts(normalize=True)
        s_counts = synthetic_data[col].dropna().astype(str).value_counts(normalize=True)

        if r_counts.empty:
            details[col] = {"applicable": False, "reason": "empty_real_column"}
            continue

        rare_cats = [cat for cat, freq in r_counts.items() if freq < rare_threshold]
        preserved = [cat for cat in rare_cats if cat in s_counts.index]
        rare_rate = (len(preserved) / len(rare_cats)) if rare_cats else None

        if rare_rate is not None:
            rare_scores.append(rare_rate)

        all_cats = sorted(set(r_counts.index) | set(s_counts.index))
        tv_distance = 0.5 * sum(
            abs(float(r_counts.get(c, 0.0)) - float(s_counts.get(c, 0.0)))
            for c in all_cats
        )

        # Categories in real but absent from synthetic
        missing_from_synth = [c for c in r_counts.index if c not in s_counts.index]
        # Categories in synthetic but absent from real
        novel_in_synth = [c for c in s_counts.index if c not in r_counts.index]

        details[col] = {
            "applicable": True,
            "real_unique_count": int(r_counts.shape[0]),
            "synth_unique_count": int(s_counts.shape[0]),
            "tv_complement": round(float(1.0 - tv_distance), 4),
            "tv_distance": round(float(tv_distance), 4),
            "rare_categories_count": len(rare_cats),
            "rare_categories_preserved": len(preserved),
            "rare_preservation_rate": round(float(rare_rate), 4) if rare_rate is not None else None,
            "rare_applicable": rare_rate is not None,
            "missing_from_synthetic": missing_from_synth[:10],
            "novel_in_synthetic": novel_in_synth[:10],
        }

    # None means "not applicable" — no rare categories existed across any column.
    # Do NOT return 1.0 as a default perfect score.
    overall_rare = round(float(np.mean(rare_scores)), 4) if rare_scores else None
    return details, overall_rare


# ---------------------------------------------------------------------------
# Correlation preservation
# ---------------------------------------------------------------------------

def compute_correlation_mae(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Pearson and Spearman correlation MAE between real and synthetic data.

    Returns a dict with:
      - pearson_mae: float or None
      - spearman_mae: float or None
      - applicable: bool
      - reason: str (when not applicable)
      - n_columns: int
    """
    num_cols = [
        c for c in real_data.columns
        if c in synthetic_data.columns
        and pd.api.types.is_numeric_dtype(real_data[c])
        and not pd.api.types.is_bool_dtype(real_data[c])
        and pd.api.types.is_numeric_dtype(synthetic_data[c])
        and real_data[c].replace([np.inf, -np.inf], np.nan).dropna().nunique() > 1
        and synthetic_data[c].replace([np.inf, -np.inf], np.nan).dropna().nunique() > 1
    ]

    if len(num_cols) < 2:
        return {
            "applicable": False,
            "reason": f"fewer_than_2_valid_numerical_columns (found {len(num_cols)})",
            "pearson_mae": None,
            "spearman_mae": None,
            "n_columns": len(num_cols),
        }

    r_clean = real_data[num_cols].replace([np.inf, -np.inf], np.nan)
    s_clean = synthetic_data[num_cols].replace([np.inf, -np.inf], np.nan)

    r_pearson = r_clean.corr(method="pearson").fillna(0.0).to_numpy()
    s_pearson = s_clean.corr(method="pearson").fillna(0.0).to_numpy()
    pearson_mae = round(float(np.mean(np.abs(r_pearson - s_pearson))), 4)

    # Spearman — use pairwise complete observations
    spearman_maes: list[float] = []
    for i, c1 in enumerate(num_cols):
        for j, c2 in enumerate(num_cols):
            if i >= j:
                continue
            pair = pd.concat([r_clean[[c1, c2]], s_clean[[c1, c2]]], axis=0).dropna()
            if len(pair) < 4:
                continue
            r_sp, _ = spearmanr(r_clean[[c1, c2]].dropna())
            s_sp, _ = spearmanr(s_clean[[c1, c2]].dropna())
            if np.isfinite(r_sp) and np.isfinite(s_sp):
                spearman_maes.append(abs(float(r_sp) - float(s_sp)))

    spearman_mae = round(float(np.mean(spearman_maes)), 4) if spearman_maes else None

    return {
        "applicable": True,
        "pearson_mae": pearson_mae,
        "spearman_mae": spearman_mae,
        "n_columns": len(num_cols),
    }


# ---------------------------------------------------------------------------
# Missing-value similarity
# ---------------------------------------------------------------------------

def compute_missing_value_similarity(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
) -> dict[str, Any]:
    """Compare per-column missing-value proportions.

    Returns per-column breakdown and an overall similarity score.
    When no column has any missing values in either dataset, the metric is
    still applicable (similarity = 1.0 is correct — both have 0% missing).
    """
    common = [c for c in real_data.columns if c in synthetic_data.columns]
    if not common:
        return {
            "applicable": False,
            "reason": "no_common_columns",
            "overall_similarity": None,
            "per_column": {},
        }

    per_column: dict[str, dict[str, Any]] = {}
    sims: list[float] = []

    for col in common:
        r_miss = float(real_data[col].isna().mean())
        s_miss = float(synthetic_data[col].isna().mean())
        sim = 1.0 - abs(r_miss - s_miss)
        sims.append(sim)
        per_column[col] = {
            "real_missing_pct": round(r_miss * 100, 2),
            "synth_missing_pct": round(s_miss * 100, 2),
            "abs_difference_pct": round(abs(r_miss - s_miss) * 100, 2),
            "similarity": round(sim, 4),
        }

    return {
        "applicable": True,
        "overall_similarity": round(float(np.mean(sims)), 4),
        "per_column": per_column,
    }


# ---------------------------------------------------------------------------
# Top-level fidelity evaluation
# ---------------------------------------------------------------------------

def evaluate_statistical_fidelity(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata_dict: dict,
    table_name: str = "student_records",
) -> dict[str, Any]:
    """Compute SDMetrics QualityReport/DiagnosticReport plus distributional metrics.

    All metrics include an `applicable` flag.  Non-applicable metrics return None
    values — the frontend must display N/A, not 0 or 1.
    """
    real_prep, synth_prep, prep_meta, _ = prepare_sdmetrics_inputs(
        real_data, synthetic_data, metadata_dict, table_name=table_name
    )
    real_tables = {table_name: real_prep}
    synth_tables = {table_name: synth_prep}

    quality_report = QualityReport()
    quality_report.generate(real_tables, synth_tables, prep_meta, verbose=False)
    quality_props = quality_report.get_properties().set_index("Property")["Score"]

    diagnostic_report = DiagnosticReport()
    diagnostic_report.generate(real_tables, synth_tables, prep_meta, verbose=False)
    diag_props = diagnostic_report.get_properties().set_index("Property")["Score"]

    num_details, wasserstein_mean = compute_numerical_fidelity_details(real_prep, synth_prep)
    cat_details, rare_preservation = compute_categorical_and_rare_preservation(real_prep, synth_prep)
    corr_result = compute_correlation_mae(real_prep, synth_prep)
    missing_result = compute_missing_value_similarity(real_prep, synth_prep)

    # Flatten correlation MAE to a single float for backward-compat storage
    corr_mae = corr_result["pearson_mae"] if corr_result["applicable"] else None

    return {
        "eval_version": FIDELITY_EVAL_VERSION,
        # SDMetrics scores
        "quality_overall": round(float(quality_report.get_score()), 4),
        "column_shapes": round(float(quality_props.get("Column Shapes", np.nan)), 4),
        "column_pair_trends": round(float(quality_props.get("Column Pair Trends", np.nan)), 4),
        "data_validity": round(float(diag_props.get("Data Validity", np.nan)), 4),
        "data_structure": round(float(diag_props.get("Data Structure", np.nan)), 4),
        # Distribution metrics — None means not applicable
        "wasserstein_mean": wasserstein_mean,
        "wasserstein_applicable": wasserstein_mean is not None,
        "correlation_mae": corr_mae,
        "correlation_details": corr_result,
        "rare_category_preservation": rare_preservation,
        "rare_category_applicable": rare_preservation is not None,
        "missing_value_similarity": missing_result["overall_similarity"],
        "missing_value_details": missing_result,
        # Detailed per-column breakdowns
        "numerical_details": num_details,
        "categorical_details": cat_details,
        # Interpretation guidance
        "metric_notes": {
            "quality_overall": "SDMetrics overall quality score (0–1, higher = closer to real). Not a privacy guarantee.",
            "wasserstein_mean": "Mean normalised Wasserstein distance across numerical columns (lower = better). N/A when no numerical columns.",
            "correlation_mae": "Pearson correlation MAE between real and synthetic (lower = better). N/A when fewer than 2 numerical columns.",
            "rare_category_preservation": "Proportion of rare categories (< 5% frequency) preserved in synthetic data. N/A when no rare categories exist.",
            "missing_value_similarity": "Mean per-column similarity of missing-value proportions (1.0 = identical pattern).",
        },
    }
