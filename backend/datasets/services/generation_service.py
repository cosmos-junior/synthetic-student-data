"""Synthesizer factory and generation job execution workflow."""

import time
import numpy as np
import pandas as pd
import sdv
import sdmetrics
import sklearn
from django.conf import settings
from django.utils import timezone
from sdv.single_table import (
    CTGANSynthesizer,
    GaussianCopulaSynthesizer,
    TVAESynthesizer,
)
from sklearn.model_selection import train_test_split

from src.synthetic_data.evaluate_models import evaluate_ml_utility
from src.synthetic_data.generation_utils import (
    apply_student_post_processing,
    run_synthesizer_pipeline,
    set_reproducible_seed,
)
from src.synthetic_data.profiling import build_sdv_metadata, compute_file_sha256
from src.synthetic_data.validation import validate_student_data

from ..models import GenerationJob, InstitutionalDataset
from . import evaluation_service as eval_svc
from .preprocessing_service import apply_preprocessing


def build_synthesizer_factory(job: GenerationJob):
    if job.model_type == GenerationJob.ModelType.GAUSSIAN_COPULA:
        return lambda metadata: GaussianCopulaSynthesizer(
            metadata,
            enforce_min_max_values=True,
            enforce_rounding=True,
        )
    if job.model_type == GenerationJob.ModelType.CTGAN:
        return lambda metadata: CTGANSynthesizer(
            metadata,
            enforce_min_max_values=True,
            enforce_rounding=True,
            epochs=job.epochs,
            batch_size=job.batch_size,
            verbose=False,
        )
    if job.model_type == GenerationJob.ModelType.TVAE:
        return lambda metadata: TVAESynthesizer(
            metadata,
            enforce_min_max_values=True,
            enforce_rounding=True,
            epochs=job.epochs,
            batch_size=job.batch_size,
            verbose=False,
        )
    raise ValueError(f"Unsupported model_type: {job.model_type}")


_build_synthesizer_factory = build_synthesizer_factory


def _check_cancelled(job: GenerationJob) -> bool:
    job.refresh_from_db(fields=["status"])
    return job.status == GenerationJob.Status.CANCELLED


def execute_generation_job(job: GenerationJob) -> GenerationJob:
    """Run a synthetic data generation experiment with stage tracking, validation, and evaluation."""

    if _check_cancelled(job):
        return job

    started = time.perf_counter()
    job.status = GenerationJob.Status.PROFILING
    job.started_at = timezone.now()
    job.sdv_version = sdv.__version__
    cfg = dict(job.model_config or {})
    cfg["dependency_versions"] = {
        "sdv": sdv.__version__,
        "sdmetrics": sdmetrics.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
    }
    job.model_config = cfg
    job.save(update_fields=["status", "started_at", "sdv_version", "model_config"])

    jobs_dir = settings.PROJECT_ROOT / "outputs" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    relative_output = f"outputs/jobs/{job.id}_{job.model_type}.csv"

    try:
        if job.dataset is not None:
            source_path = settings.PROJECT_ROOT / job.dataset.file_path
            raw_df = pd.read_csv(source_path)
            training_df, prep_decisions = apply_preprocessing(raw_df, job.dataset.preprocessing_config or {})
            is_student_case = (
                job.dataset.category == InstitutionalDataset.Category.STUDENT_ACADEMIC
                and {"coursework_score", "exam_score", "final_score", "grade", "academic_status"}.issubset(
                    training_df.columns
                )
            )
            id_cols = [
                col for col, sdtype in job.dataset.column_overrides.items()
                if sdtype == "id" and col in training_df.columns
            ] or [c for c in job.dataset.profile_json.get("identifier_candidates", []) if c in training_df.columns]
            table_name = "records"
            job.dataset_fingerprint = job.dataset.file_sha256
            job.metadata_version = job.dataset.metadata_version
            job.preprocessing_decisions = prep_decisions
            model_df = training_df.drop(columns=id_cols, errors="ignore")
            overrides = {
                k: v for k, v in job.dataset.column_overrides.items()
                if k in model_df.columns and v != "id"
            }
            metadata = build_sdv_metadata(model_df, table_name=table_name, column_overrides=overrides)
        else:
            default_path = settings.PROJECT_ROOT / "data" / "processed" / "student_training_data.csv"
            training_df = pd.read_csv(default_path)
            is_student_case = True
            id_cols = ["student_id"]
            table_name = "student_records"
            job.dataset_fingerprint = compute_file_sha256(default_path)
            job.metadata_version = 1
            job.preprocessing_decisions = {"missing_strategy": "keep", "excluded_columns": ["student_id"]}
            model_df = training_df.copy()
            metadata = None

        job.training_row_count = len(training_df)

        if _check_cancelled(job):
            return job

        job.status = GenerationJob.Status.TRAINING
        job.save(update_fields=["status", "training_row_count", "dataset_fingerprint", "metadata_version", "preprocessing_decisions"])

        df = run_synthesizer_pipeline(
            synthesizer_factory=build_synthesizer_factory(job),
            model_name=job.get_model_type_display(),
            output_filename=f"jobs/{job.id}_{job.model_type}.csv",
            number_of_rows=job.num_rows,
            training_data=training_df,
            metadata=metadata,
            table_name=table_name,
            identifier_columns=id_cols,
            apply_student_rules=is_student_case,
            random_seed=job.random_seed,
        )

        if _check_cancelled(job):
            return job

        job.status = GenerationJob.Status.VALIDATING
        job.save(update_fields=["status"])

        errors = validate_student_data(df) if (is_student_case and "student_id" in df.columns) else []
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        numeric_summary = df[numeric_cols].agg(["mean", "std", "min", "max"]).round(2).to_dict() if numeric_cols else {}

        job.output_file = relative_output
        job.validation_passed = len(errors) == 0
        job.validation_errors = errors
        job.summary_stats = {"num_records": len(df), "numeric": numeric_summary}
        if "academic_status" in df.columns:
            job.summary_stats["academic_status_counts"] = df["academic_status"].value_counts().to_dict()
        if "programme" in df.columns:
            job.summary_stats["programme_counts"] = df["programme"].value_counts().to_dict()

        if _check_cancelled(job):
            return job

        job.status = GenerationJob.Status.EVALUATING
        job.save(update_fields=["status", "output_file", "validation_passed", "validation_errors", "summary_stats"])

        try:
            # Resolve via datasets.services if patched in tests, otherwise evaluation_service
            import datasets.services as svc_pkg

            eval_real = model_df
            eval_synth = df.drop(columns=id_cols, errors="ignore")
            eval_meta = (metadata or build_sdv_metadata(eval_real, table_name=table_name)).to_dict()

            fidelity = svc_pkg.evaluate_statistical_fidelity(eval_real, eval_synth, eval_meta, table_name=table_name)

            holdout_ref = None
            train_ref = eval_real
            if len(eval_real) >= 30:
                try:
                    train_ref, holdout_ref = train_test_split(
                        eval_real, test_size=0.2, random_state=job.random_seed
                    )
                except Exception:
                    train_ref, holdout_ref = eval_real, None

            privacy = svc_pkg.evaluate_privacy_risk(
                train_ref,
                eval_synth,
                eval_meta,
                table_name=table_name,
                holdout_data=holdout_ref,
                random_seed=job.random_seed,
            )

            ml_utility = {}
            target_col = (job.model_config or {}).get("target_column") or (
                "academic_status" if is_student_case and "academic_status" in eval_real.columns else None
            )
            reg_col = (job.model_config or {}).get("regression_target") or (
                "final_score" if is_student_case and "final_score" in eval_real.columns else None
            )
            if target_col and target_col in eval_real.columns and len(eval_real) >= 30:
                set_reproducible_seed(job.random_seed)
                stratify_col = eval_real[target_col] if eval_real[target_col].value_counts().min() >= 2 else None
                r_train, r_test = train_test_split(
                    eval_real, test_size=0.2, random_state=job.random_seed, stratify=stratify_col
                )
                holdout_synth = build_synthesizer_factory(job)(
                    build_sdv_metadata(r_train, table_name=table_name)
                )
                holdout_synth.fit({table_name: r_train})
                sampled = holdout_synth.sample(num_rows=len(r_train))
                split_df = sampled[table_name] if isinstance(sampled, dict) else sampled
                if is_student_case:
                    split_df = apply_student_post_processing(split_df)
                feat_cols = [c for c in eval_real.columns if c not in {target_col, reg_col, "grade", "exam_score"}]
                ml_utility = {
                    "target_column": target_col,
                    "regression_target": reg_col,
                    "trtr": evaluate_ml_utility(
                        r_train, r_test, target_column=target_col, regression_target=reg_col, features=feat_cols
                    ),
                    "tstr": evaluate_ml_utility(
                        split_df, r_test, target_column=target_col, regression_target=reg_col, features=feat_cols
                    ),
                }

            suitability = eval_svc.build_suitability_assessment(fidelity, privacy, ml_utility)
            job.evaluation_json = {
                "fidelity": fidelity,
                "privacy": privacy,
                "ml_utility": ml_utility,
                "suitability_assessment": suitability,
            }
        except Exception as eval_exc:
            job.evaluation_json = {"evaluation_error": str(eval_exc)}

        job.status = GenerationJob.Status.COMPLETED
        job.completed_at = timezone.now()
        job.duration_seconds = round(time.perf_counter() - started, 2)
    except Exception as exc:
        job.status = GenerationJob.Status.FAILED
        job.error_message = str(exc)
        job.completed_at = timezone.now()
        job.duration_seconds = round(time.perf_counter() - started, 2)

    job.save()
    return job
