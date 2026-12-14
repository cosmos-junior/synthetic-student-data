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
from src.synthetic_data.fidelity_evaluation import FIDELITY_EVAL_VERSION
from src.synthetic_data.generation_utils import (
    apply_student_post_processing,
    run_synthesizer_pipeline,
    set_reproducible_seed,
)
from src.synthetic_data.privacy_evaluation import PRIVACY_EVAL_VERSION
from src.synthetic_data.profiling import build_sdv_metadata, compute_file_sha256
from src.synthetic_data.validation import validate_student_data

from ..models import GenerationJob, InstitutionalDataset
from . import evaluation_service as eval_svc
from .preprocessing_service import apply_preprocessing, apply_preprocessing_train_test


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


def _resolve_job_dataset_context(job: GenerationJob) -> tuple:
    """Load and preprocess raw/modeling inputs and metadata for a GenerationJob.

    Returns: (raw_df, training_df, prep_decisions, model_df, id_cols, overrides,
              table_name, is_student_case, metadata, quasi_id_cols, sensitive_cols)
    """
    if job.dataset is not None:
        source_path = settings.PROJECT_ROOT / job.dataset.file_path
        if job.dataset_fingerprint and compute_file_sha256(source_path) != job.dataset_fingerprint:
            raise ValueError("The uploaded dataset changed after this experiment was created.")
        raw_df = pd.read_csv(source_path)
        privacy_snapshot = job.privacy_config_snapshot or {}
        has_config_snapshot = "quasi_identifier_columns" in privacy_snapshot
        prep_config = job.preprocessing_config_snapshot if has_config_snapshot else job.dataset.preprocessing_config or {}
        training_df, prep_decisions = apply_preprocessing(raw_df, prep_config)
        is_student_case = (
            job.dataset.category == InstitutionalDataset.Category.STUDENT_ACADEMIC
            and {"coursework_score", "exam_score", "final_score", "grade", "academic_status"}.issubset(
                training_df.columns
            )
        )
        overrides_snapshot = (
            job.column_overrides_snapshot if has_config_snapshot else job.dataset.column_overrides
        )
        if has_config_snapshot:
            id_cols = [
                column for column in privacy_snapshot.get("direct_identifier_columns", [])
                if column in training_df.columns
            ]
        else:
            id_cols = [
                col for col, sdtype in overrides_snapshot.items()
                if sdtype == "id" and col in training_df.columns
            ] or [c for c in job.dataset.profile_json.get("identifier_candidates", []) if c in training_df.columns]
        table_name = "records"
        model_df = training_df.drop(columns=id_cols, errors="ignore")
        overrides = {
            k: v for k, v in overrides_snapshot.items()
            if k in model_df.columns and v != "id"
        }
        metadata = build_sdv_metadata(model_df, table_name=table_name, column_overrides=overrides)
        privacy_excluded = set(privacy_snapshot.get("privacy_excluded_columns", []))
        quasi_id_cols = list(
            privacy_snapshot.get("quasi_identifier_columns", job.dataset.quasi_identifier_columns or [])
        )
        sensitive_cols = list(
            privacy_snapshot.get("sensitive_attribute_columns", job.dataset.sensitive_attribute_columns or [])
        )
        quasi_id_cols = [column for column in quasi_id_cols if column not in privacy_excluded]
        sensitive_cols = [column for column in sensitive_cols if column not in privacy_excluded]
        return raw_df, training_df, prep_decisions, model_df, id_cols, overrides, table_name, is_student_case, metadata, quasi_id_cols, sensitive_cols

    # Built-in student dataset
    default_path = settings.PROJECT_ROOT / "data" / "processed" / "student_training_data.csv"
    raw_df = pd.read_csv(default_path)
    prep_config = {"missing_strategy": "keep", "excluded_columns": ["student_id"]}
    training_df = raw_df.copy()
    is_student_case = True
    id_cols = ["student_id"]
    table_name = "student_records"
    model_df = training_df.copy()
    overrides = {"year_of_study": "ordinal"}
    # Student-specific privacy columns for the built-in dataset only
    quasi_id_cols = ["age", "gender", "programme", "year_of_study"]
    sensitive_cols = ["grade", "academic_status"]
    return raw_df, training_df, prep_config, model_df, id_cols, overrides, table_name, is_student_case, None, quasi_id_cols, sensitive_cols


def _compute_job_evaluation_payload(
    job: GenerationJob,
    raw_df: pd.DataFrame,
    model_df: pd.DataFrame,
    synth_df: pd.DataFrame,
    metadata,
    overrides: dict,
    id_cols: list[str],
    prep_config: dict,
    table_name: str,
    is_student_case: bool,
    quasi_id_cols: list[str] | None = None,
    sensitive_cols: list[str] | None = None,
) -> dict:
    """Run fidelity, leak-free privacy, and optional in-job ML utility evaluation."""
    import datasets.services as svc_pkg

    eval_real = model_df
    eval_synth = synth_df.drop(columns=id_cols, errors="ignore")
    eval_meta = (metadata or build_sdv_metadata(eval_real, table_name=table_name)).to_dict()

    fidelity = svc_pkg.evaluate_statistical_fidelity(eval_real, eval_synth, eval_meta, table_name=table_name)

    # Leak-free privacy evaluation: split raw data FIRST into member train and non-member holdout,
    # fit preprocessing/metadata/synthesizer strictly on member records, and evaluate on that dedicated sample.
    if len(raw_df) >= 50:
        raw_member, raw_holdout = train_test_split(
            raw_df, test_size=0.3, random_state=job.random_seed
        )
        prep_member, prep_holdout = apply_preprocessing_train_test(raw_member, raw_holdout, prep_config)
        priv_member = prep_member.drop(columns=id_cols, errors="ignore")
        priv_holdout = prep_holdout.drop(columns=id_cols, errors="ignore")

        priv_meta = build_sdv_metadata(
            priv_member,
            table_name=table_name,
            column_overrides={k: v for k, v in overrides.items() if k in priv_member.columns and v != "id"},
        )
        set_reproducible_seed(job.random_seed)
        priv_synth = build_synthesizer_factory(job)(priv_meta)
        priv_synth.fit({table_name: priv_member})
        priv_sampled = priv_synth.sample(num_rows=len(priv_member))
        priv_synth_df = priv_sampled[table_name] if isinstance(priv_sampled, dict) else priv_sampled
        if is_student_case:
            priv_synth_df = apply_student_post_processing(priv_synth_df)

        privacy = svc_pkg.evaluate_privacy_risk(
            priv_member,
            priv_synth_df,
            priv_meta.to_dict(),
            table_name=table_name,
            holdout_data=priv_holdout,
            random_seed=job.random_seed,
            reference_population_label="dedicated_member_split_70pct",
            known_columns=quasi_id_cols or [],
            sensitive_columns=sensitive_cols or [],
        )
    else:
        privacy = svc_pkg.evaluate_privacy_risk(
            eval_real,
            eval_synth,
            eval_meta,
            table_name=table_name,
            holdout_data=None,
            random_seed=job.random_seed,
            reference_population_label="full_preprocessed_training_data",
            known_columns=quasi_id_cols or [],
            sensitive_columns=sensitive_cols or [],
        )

    ml_utility = {}
    target_col = (job.model_config or {}).get("target_column") or (
        "academic_status" if is_student_case and "academic_status" in eval_real.columns else None
    )
    reg_col = (job.model_config or {}).get("regression_target") or (
        "final_score" if is_student_case and "final_score" in eval_real.columns else None
    )
    if target_col and target_col in raw_df.columns and len(raw_df) >= 30:
        set_reproducible_seed(job.random_seed)
        ml_raw = raw_df.dropna(subset=[target_col]).reset_index(drop=True)
        if len(ml_raw) >= 30:
            stratify_col = ml_raw[target_col] if ml_raw[target_col].value_counts().min() >= 2 else None
            raw_ml_train, raw_ml_test = train_test_split(
                ml_raw, test_size=0.2, random_state=job.random_seed, stratify=stratify_col
            )
            prep_ml_train, prep_ml_test = apply_preprocessing_train_test(raw_ml_train, raw_ml_test, prep_config)
            r_train = prep_ml_train.drop(columns=id_cols, errors="ignore")
            r_test = prep_ml_test.drop(columns=id_cols, errors="ignore")
            ml_meta = build_sdv_metadata(
                r_train,
                table_name=table_name,
                column_overrides={k: v for k, v in overrides.items() if k in r_train.columns and v != "id"},
            )
            holdout_synth = build_synthesizer_factory(job)(ml_meta)
            holdout_synth.fit({table_name: r_train})
            sampled = holdout_synth.sample(num_rows=len(r_train))
            split_df = sampled[table_name] if isinstance(sampled, dict) else sampled
            if is_student_case:
                split_df = apply_student_post_processing(split_df)
            feat_cols = [c for c in r_train.columns if c not in {target_col, reg_col, "grade", "exam_score"}]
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
    return {
        "fidelity": fidelity,
        "privacy": privacy,
        "privacy_configuration_snapshot": job.privacy_config_snapshot or {},
        "preprocessing_configuration_snapshot": job.preprocessing_config_snapshot or prep_config,
        "ml_utility": ml_utility,
        "suitability_assessment": suitability,
    }


def evaluate_existing_job(job: GenerationJob) -> GenerationJob:
    """Compute and persist evaluation_json for an already-completed job from its saved synthetic CSV."""
    if not job.output_file:
        raise ValueError("Generation job has no saved output CSV to evaluate.")
    synth_path = settings.PROJECT_ROOT / job.output_file
    if not synth_path.exists():
        raise FileNotFoundError(f"Saved synthetic CSV not found: {job.output_file}")

    raw_df, _, prep_config, model_df, id_cols, overrides, table_name, is_student_case, metadata, quasi_id_cols, sensitive_cols = (
        _resolve_job_dataset_context(job)
    )
    synth_df = pd.read_csv(synth_path)
    try:
        job.evaluation_json = _compute_job_evaluation_payload(
            job=job,
            raw_df=raw_df,
            model_df=model_df,
            synth_df=synth_df,
            metadata=metadata,
            overrides=overrides,
            id_cols=id_cols,
            prep_config=job.preprocessing_config_snapshot
            if "quasi_identifier_columns" in (job.privacy_config_snapshot or {})
            else (job.dataset.preprocessing_config if job.dataset else {}) or {},
            table_name=table_name,
            is_student_case=is_student_case,
            quasi_id_cols=quasi_id_cols,
            sensitive_cols=sensitive_cols,
        )
        job.fidelity_eval_version = FIDELITY_EVAL_VERSION
        job.privacy_eval_version = PRIVACY_EVAL_VERSION
    except Exception as eval_exc:
        job.evaluation_json = {"evaluation_error": str(eval_exc)}
    job.save(update_fields=["evaluation_json", "fidelity_eval_version", "privacy_eval_version"])
    return job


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
        raw_df, training_df, prep_decisions, model_df, id_cols, overrides, table_name, is_student_case, metadata, quasi_id_cols, sensitive_cols = (
            _resolve_job_dataset_context(job)
        )
        if job.dataset is not None:
            has_config_snapshot = "quasi_identifier_columns" in (job.privacy_config_snapshot or {})
            prep_config = (
                job.preprocessing_config_snapshot
                if has_config_snapshot
                else job.dataset.preprocessing_config or {}
            )
            if not job.dataset_fingerprint:
                job.dataset_fingerprint = job.dataset.file_sha256
            if not job.metadata_version:
                job.metadata_version = job.dataset.metadata_version
            job.preprocessing_decisions = prep_decisions
        else:
            default_path = settings.PROJECT_ROOT / "data" / "processed" / "student_training_data.csv"
            prep_config = prep_decisions
            job.dataset_fingerprint = compute_file_sha256(default_path)
            job.metadata_version = 1
            job.preprocessing_decisions = prep_config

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
            job.evaluation_json = _compute_job_evaluation_payload(
                job=job,
                raw_df=raw_df,
                model_df=model_df,
                synth_df=df,
                metadata=metadata,
                overrides=overrides,
                id_cols=id_cols,
                prep_config=prep_config,
                table_name=table_name,
                is_student_case=is_student_case,
                quasi_id_cols=quasi_id_cols,
                sensitive_cols=sensitive_cols,
            )
            job.fidelity_eval_version = FIDELITY_EVAL_VERSION
            job.privacy_eval_version = PRIVACY_EVAL_VERSION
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
