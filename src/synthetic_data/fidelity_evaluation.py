"""Modular statistical fidelity evaluation using SDMetrics and distribution comparisons."""

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sdmetrics.reports import DiagnosticReport, QualityReport

from src.synthetic_data.profiling import prepare_sdmetrics_inputs


def compute_numerical_fidelity_details(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
) -> tuple[dict[str, dict[str, float | None]], float | None]:
    """Compare numerical means, medians, stds, quantiles, and normalized Wasserstein distance."""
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
        r = real_data[col].dropna().astype(float)
        s = synthetic_data[col].dropna().astype(float)
        if r.empty or s.empty:
            continue
        span = max(float(r.max() - r.min()), 1.0)
        w_norm = float(wasserstein_distance(r.to_numpy(), s.to_numpy())) / span
        w_dists.append(w_norm)
        details[col] = {
            "real_mean": round(float(r.mean()), 4),
            "synth_mean": round(float(s.mean()), 4),
            "real_median": round(float(r.median()), 4),
            "synth_median": round(float(s.median()), 4),
            "real_std": round(float(r.std()), 4) if len(r) > 1 else 0.0,
            "synth_std": round(float(s.std()), 4) if len(s) > 1 else 0.0,
            "real_q25": round(float(r.quantile(0.25)), 4),
            "synth_q25": round(float(s.quantile(0.25)), 4),
            "real_q75": round(float(r.quantile(0.75)), 4),
            "synth_q75": round(float(s.quantile(0.75)), 4),
            "wasserstein_norm": round(w_norm, 4),
        }

    w_mean = round(float(np.mean(w_dists)), 4) if w_dists else None
    return details, w_mean


def compute_categorical_and_rare_preservation(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    rare_threshold: float = 0.05,
) -> tuple[dict[str, dict[str, Any]], float | None]:
    """Compare categorical proportions and measure rare-category preservation."""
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
        rare_cats = [cat for cat, freq in r_counts.items() if freq < rare_threshold]
        preserved = [cat for cat in rare_cats if cat in s_counts.index]
        rare_rate = (len(preserved) / len(rare_cats)) if rare_cats else 1.0
        if rare_cats:
            rare_scores.append(rare_rate)

        all_cats = sorted(set(r_counts.index) | set(s_counts.index))
        tv_distance = 0.5 * sum(abs(float(r_counts.get(c, 0.0)) - float(s_counts.get(c, 0.0))) for c in all_cats)
        details[col] = {
            "tv_complement": round(float(1.0 - tv_distance), 4),
            "rare_categories_count": len(rare_cats),
            "rare_categories_preserved": len(preserved),
            "rare_preservation_rate": round(float(rare_rate), 4),
        }

    overall_rare = round(float(np.mean(rare_scores)), 4) if rare_scores else 1.0
    return details, overall_rare


def compute_correlation_mae(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> float | None:
    """Compute Mean Absolute Error between real and synthetic Pearson correlation matrices."""
    num_cols = [
        c for c in real_data.columns
        if c in synthetic_data.columns
        and pd.api.types.is_numeric_dtype(real_data[c])
        and not pd.api.types.is_bool_dtype(real_data[c])
        and pd.api.types.is_numeric_dtype(synthetic_data[c])
        and real_data[c].nunique(dropna=True) > 1
        and synthetic_data[c].nunique(dropna=True) > 1
    ]
    if len(num_cols) < 2:
        return None
    r_corr = real_data[num_cols].corr().fillna(0.0).to_numpy()
    s_corr = synthetic_data[num_cols].corr().fillna(0.0).to_numpy()
    return round(float(np.mean(np.abs(r_corr - s_corr))), 4)


def compute_missing_value_similarity(real_data: pd.DataFrame, synthetic_data: pd.DataFrame) -> float:
    """Compute similarity of per-column missing-value proportions (1.0 = identical pattern)."""
    common = [c for c in real_data.columns if c in synthetic_data.columns]
    if not common:
        return 1.0
    sims = []
    for col in common:
        r_miss = float(real_data[col].isna().mean())
        s_miss = float(synthetic_data[col].isna().mean())
        sims.append(1.0 - abs(r_miss - s_miss))
    return round(float(np.mean(sims)), 4)


def evaluate_statistical_fidelity(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata_dict: dict,
    table_name: str = "student_records",
) -> dict[str, Any]:
    """Compute SDMetrics QualityReport/DiagnosticReport plus distributional & correlation metrics."""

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
    corr_mae = compute_correlation_mae(real_prep, synth_prep)
    missing_sim = compute_missing_value_similarity(real_prep, synth_prep)

    return {
        "quality_overall": round(float(quality_report.get_score()), 4),
        "column_shapes": round(float(quality_props.get("Column Shapes", np.nan)), 4),
        "column_pair_trends": round(float(quality_props.get("Column Pair Trends", np.nan)), 4),
        "data_validity": round(float(diag_props.get("Data Validity", np.nan)), 4),
        "data_structure": round(float(diag_props.get("Data Structure", np.nan)), 4),
        "wasserstein_mean": wasserstein_mean,
        "correlation_mae": corr_mae,
        "rare_category_preservation": rare_preservation,
        "missing_value_similarity": missing_sim,
        "numerical_details": num_details,
        "categorical_details": cat_details,
    }
