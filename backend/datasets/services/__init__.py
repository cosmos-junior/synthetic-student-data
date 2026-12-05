"""Focused service modules re-exported for backward compatibility."""

from .dataset_service import ingest_uploaded_dataset, log_audit_event
from .evaluation_service import (
    build_suitability_assessment,
    evaluate_privacy_risk,
    evaluate_statistical_fidelity,
    run_comparative_evaluation,
)
from .generation_service import (
    _build_synthesizer_factory,
    build_synthesizer_factory,
    evaluate_existing_job,
    execute_generation_job,
)
from .ml_utility_service import run_ml_utility_evaluation
from .preprocessing_service import _apply_preprocessing, apply_preprocessing
from .report_service import build_experiment_pdf_report

__all__ = [
    "_apply_preprocessing",
    "_build_synthesizer_factory",
    "apply_preprocessing",
    "build_experiment_pdf_report",
    "build_suitability_assessment",
    "build_synthesizer_factory",
    "evaluate_existing_job",
    "evaluate_privacy_risk",
    "evaluate_statistical_fidelity",
    "execute_generation_job",
    "ingest_uploaded_dataset",
    "log_audit_event",
    "run_comparative_evaluation",
    "run_ml_utility_evaluation",
]
