"""Fidelity, privacy, suitability assessment, and benchmark evaluation services."""

import math
from src.synthetic_data.evaluate_models import (
    evaluate_all_models,
    evaluate_privacy_risk,
    evaluate_statistical_fidelity,
)
from src.synthetic_data.privacy_evaluation import PRIVACY_EVAL_VERSION
from src.synthetic_data.fidelity_evaluation import FIDELITY_EVAL_VERSION
from ..models import EvaluationResult


def build_suitability_assessment(fidelity: dict, privacy: dict, ml_utility: dict) -> dict:
    """Generate a transparent, research-oriented suitability summary without overclaiming privacy."""
    quality = fidelity.get("quality_overall", 0)
    pair_trends = fidelity.get("column_pair_trends", 0)
    preserved_well = []
    not_preserved = []

    if quality >= 0.85:
        preserved_well.append("Overall marginal column distributions and structure are well preserved.")
    else:
        not_preserved.append("Marginal distributions show noticeable drift from the reference dataset.")

    if pair_trends >= 0.80:
        preserved_well.append("Bivariate column-pair correlations and trends are well captured.")
    else:
        not_preserved.append("Inter-column relationships (pair trends) degraded during synthesis.")

    risk_label = privacy.get("privacy_risk_label", "Moderate observed risk (empirical)")
    privacy_notes = (
        f"Empirical assessment indicates {risk_label.lower()} "
        f"(DCR Baseline Protection={privacy.get('dcr_baseline_protection')}, "
        f"Exact Duplicates={privacy.get('exact_duplicate_rate')}, "
        f"MIA AUC={privacy.get('mia_roc_auc')}). "
        "These indicators are NOT a formal Differential Privacy guarantee and do not authorize unrestricted sharing."
    )

    if ml_utility and ml_utility.get("tstr"):
        tstr_f1 = ml_utility["tstr"].get("status_macro_f1")
        trtr_f1 = ml_utility.get("trtr", {}).get("status_macro_f1")
        ml_note = (
            f"Leak-free TSTR Macro-F1={tstr_f1} compared to TRTR baseline={trtr_f1}."
            if tstr_f1 is not None
            else "Downstream ML utility evaluated on held-out real test partition."
        )
    else:
        ml_note = "Downstream ML utility was not evaluated on this run; use ML Utility page for target-specific TRTR/TSTR."

    return {
        "preserved_well": preserved_well,
        "not_preserved_well": not_preserved,
        "privacy_assessment": privacy_notes,
        "ml_utility_assessment": ml_note,
        "limitations": [
            "Empirical privacy metrics cannot rule out all membership or attribute inference attacks.",
            "Post-processed derived fields reflect deterministic domain rules rather than purely learned joint noise.",
        ],
    }


def _clean_float(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)


def run_comparative_evaluation() -> list[EvaluationResult]:
    """Run leak-free comparative evaluation across all models and persist results."""

    summary_df = evaluate_all_models()
    results = []
    for record in summary_df.to_dict(orient="records"):
        obj, _ = EvaluationResult.objects.update_or_create(
            model_name=record["model"],
            defaults={
                "quality_overall": _clean_float(record["quality_overall"]),
                "column_shapes": _clean_float(record["column_shapes"]),
                "column_pair_trends": _clean_float(record["column_pair_trends"]),
                "data_validity": _clean_float(record["data_validity"]),
                "data_structure": _clean_float(record["data_structure"]),
                "new_row_synthesis": _clean_float(record.get("new_row_synthesis")),
                "dcr_baseline_protection": _clean_float(record.get("dcr_baseline_protection")),
                "disclosure_protection": _clean_float(record.get("disclosure_protection")),
                "dcr_mean": _clean_float(record.get("dcr_mean")),
                "dcr_min": _clean_float(record.get("dcr_min")),
                "dcr_p05": _clean_float(record.get("dcr_p05")),
                "exact_duplicate_rate": _clean_float(record.get("exact_duplicate_rate")),
                "near_duplicate_rate": _clean_float(record.get("near_duplicate_rate")),
                "membership_inference_risk": _clean_float(record.get("membership_inference_risk")),
                "privacy_risk_label": record.get("privacy_risk_label", ""),
                "status_accuracy": _clean_float(record["status_accuracy"]),
                "status_macro_f1": _clean_float(record["status_macro_f1"]),
                "final_score_r2": _clean_float(record["final_score_r2"]),
                "final_score_rmse": _clean_float(record["final_score_rmse"]),
            },
        )
        results.append(obj)
    return results


__all__ = [
    "build_suitability_assessment",
    "evaluate_privacy_risk",
    "evaluate_statistical_fidelity",
    "run_comparative_evaluation",
]
