"""Workflows for dataset upload/profiling, preprocessing, generation, evaluation, and PDF reports."""

import io
import math
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import sdv
from django.conf import settings
from django.utils import timezone
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from scipy.stats import wasserstein_distance
from sdv.single_table import (
    CTGANSynthesizer,
    GaussianCopulaSynthesizer,
    TVAESynthesizer,
)
from sklearn.model_selection import train_test_split

from src.synthetic_data.evaluate_models import (
    evaluate_all_models,
    evaluate_generic_ml_task,
    evaluate_ml_utility,
    evaluate_privacy_risk,
    evaluate_statistical_fidelity,
    recommend_ml_targets,
)
from src.synthetic_data.generation_utils import (
    apply_student_post_processing,
    run_synthesizer_pipeline,
    set_reproducible_seed,
)
from src.synthetic_data.profiling import (
    build_metadata_warnings,
    build_sdv_metadata,
    compute_file_sha256,
    profile_dataframe,
    validate_uploaded_csv,
)
from src.synthetic_data.validation import validate_student_data

from .models import (
    AuditLog,
    EvaluationResult,
    GenerationJob,
    InstitutionalDataset,
    MLUtilityEvaluation,
)


def log_audit_event(user, action: str, resource_type: str, resource_id: str = "", details: dict | None = None):
    AuditLog.objects.create(
        user=user if (user and user.is_authenticated) else None,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id),
        details=details or {},
    )


def ingest_uploaded_dataset(
    user,
    uploaded_file,
    name: str,
    description: str,
    category: str,
    authorization_confirmed: bool,
    workspace=None,
) -> InstitutionalDataset:
    """Validate, store privately, profile, and build SDV metadata for an uploaded CSV."""

    if not authorization_confirmed:
        raise ValueError("Authorization confirmation is required before processing institutional data.")

    dataset_id = uuid.uuid4()
    safe_dir = settings.PROJECT_ROOT / "data" / "uploads" / str(user.id)
    safe_dir.mkdir(parents=True, exist_ok=True)
    dest_path = safe_dir / f"{dataset_id}.csv"

    with open(dest_path, "wb+") as destination:
        for chunk in uploaded_file.chunks():
            destination.write(chunk)

    try:
        df, warnings_list = validate_uploaded_csv(
            dest_path,
            original_filename=uploaded_file.name,
            content_type=getattr(uploaded_file, "content_type", ""),
        )
    except Exception:
        if dest_path.exists():
            dest_path.unlink()
        raise

    profile = profile_dataframe(df)
    overrides = {
        col_info["name"]: col_info["detected_sdtype"]
        for col_info in profile["columns"]
    }
    all_warnings = list(dict.fromkeys(warnings_list + build_metadata_warnings(profile, overrides)))
    model_df = df.drop(columns=profile["identifier_candidates"], errors="ignore")
    metadata = build_sdv_metadata(
        model_df,
        table_name="records",
        column_overrides={k: v for k, v in overrides.items() if k in model_df.columns and v != "id"},
    )

    dataset = InstitutionalDataset.objects.create(
        id=dataset_id,
        workspace=workspace,
        name=name or Path(uploaded_file.name).stem,
        description=description,
        category=category,
        original_filename=Path(uploaded_file.name).name,
        file_path=f"data/uploads/{user.id}/{dataset_id}.csv",
        file_size_bytes=dest_path.stat().st_size,
        file_sha256=compute_file_sha256(dest_path),
        row_count=profile["row_count"],
        column_count=profile["column_count"],
        authorization_confirmed=True,
        profile_json=profile,
        metadata_json=metadata.to_dict(),
        column_overrides=overrides,
        preprocessing_config={"missing_strategy": "keep", "excluded_columns": []},
        metadata_confirmed=False,
        validation_warnings=all_warnings,
        owner=user,
    )
    log_audit_event(
        user,
        "upload_dataset",
        "InstitutionalDataset",
        str(dataset.id),
        {"filename": dataset.original_filename, "rows": dataset.row_count},
    )
    return dataset


def _apply_preprocessing(df: pd.DataFrame, preprocessing_config: dict) -> tuple[pd.DataFrame, dict]:
    """Apply configured preprocessing to a modeling copy without modifying the original file."""
    work_df = df.copy()
    excluded = [c for c in preprocessing_config.get("excluded_columns", []) if c in work_df.columns]
    if excluded:
        work_df = work_df.drop(columns=excluded)

    strategy = preprocessing_config.get("missing_strategy", "keep")
    rows_before = len(work_df)
    if strategy == "drop_rows":
        work_df = work_df.dropna().reset_index(drop=True)
    elif strategy == "impute_median_mode":
        for col in work_df.columns:
            if work_df[col].isna().any():
                if pd.api.types.is_numeric_dtype(work_df[col]):
                    work_df[col] = work_df[col].fillna(work_df[col].median())
                else:
                    mode_vals = work_df[col].mode(dropna=True)
                    work_df[col] = work_df[col].fillna(mode_vals.iloc[0] if len(mode_vals) else "UNKNOWN")

    decisions = {
        "missing_strategy": strategy,
        "excluded_columns": excluded,
        "rows_before_preprocessing": rows_before,
        "rows_after_preprocessing": len(work_df),
    }
    return work_df, decisions


def _build_synthesizer_factory(job: GenerationJob):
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


def _compute_wasserstein_summary(real_df: pd.DataFrame, synth_df: pd.DataFrame) -> float | None:
    num_cols = [
        c for c in real_df.columns
        if c in synth_df.columns and pd.api.types.is_numeric_dtype(real_df[c]) and pd.api.types.is_numeric_dtype(synth_df[c])
    ]
    if not num_cols:
        return None
    dists = []
    for col in num_cols:
        r_vals = real_df[col].dropna().to_numpy(dtype=float)
        s_vals = synth_df[col].dropna().to_numpy(dtype=float)
        if len(r_vals) > 0 and len(s_vals) > 0:
            span = max(float(np.max(r_vals) - np.min(r_vals)), 1.0)
            dists.append(float(wasserstein_distance(r_vals, s_vals)) / span)
    return round(float(np.mean(dists)), 4) if dists else None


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

    risk_label = privacy.get("privacy_risk_label", "Moderate observed risk")
    privacy_notes = (
        f"Empirical assessment indicates {risk_label.lower()} "
        f"(DCR Baseline Protection={privacy.get('dcr_baseline_protection')}, "
        f"Exact Duplicates={privacy.get('exact_duplicate_rate')}). "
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
        ml_note = "Downstream ML utility was not evaluated (no suitable target column or insufficient rows)."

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
    job.save(update_fields=["status", "started_at", "sdv_version"])

    jobs_dir = settings.PROJECT_ROOT / "outputs" / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    relative_output = f"outputs/jobs/{job.id}_{job.model_type}.csv"

    try:
        if job.dataset is not None:
            source_path = settings.PROJECT_ROOT / job.dataset.file_path
            raw_df = pd.read_csv(source_path)
            training_df, prep_decisions = _apply_preprocessing(raw_df, job.dataset.preprocessing_config or {})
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
            synthesizer_factory=_build_synthesizer_factory(job),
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
        job.summary_stats = {
            "num_records": len(df),
            "numeric": numeric_summary,
        }
        if "academic_status" in df.columns:
            job.summary_stats["academic_status_counts"] = df["academic_status"].value_counts().to_dict()
        if "programme" in df.columns:
            job.summary_stats["programme_counts"] = df["programme"].value_counts().to_dict()

        if _check_cancelled(job):
            return job

        job.status = GenerationJob.Status.EVALUATING
        job.save(update_fields=["status", "output_file", "validation_passed", "validation_errors", "summary_stats"])

        try:
            eval_real = model_df
            eval_synth = df.drop(columns=id_cols, errors="ignore")
            eval_meta = (metadata or build_sdv_metadata(eval_real, table_name=table_name)).to_dict()

            fidelity = evaluate_statistical_fidelity(eval_real, eval_synth, eval_meta, table_name=table_name)
            wasserstein_mean = _compute_wasserstein_summary(eval_real, eval_synth)
            if wasserstein_mean is not None:
                fidelity["wasserstein_mean"] = wasserstein_mean

            holdout_ref = None
            train_ref = eval_real
            if len(eval_real) >= 30:
                try:
                    train_ref, holdout_ref = train_test_split(
                        eval_real, test_size=0.2, random_state=job.random_seed
                    )
                except Exception:
                    train_ref, holdout_ref = eval_real, None

            privacy = evaluate_privacy_risk(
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
                holdout_synth = _build_synthesizer_factory(job)(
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

            suitability = build_suitability_assessment(fidelity, privacy, ml_utility)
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


def run_ml_utility_evaluation(evaluation: MLUtilityEvaluation) -> MLUtilityEvaluation:
    """Run leak-free TRTR vs TSTR ML utility evaluation for a GenerationJob and target."""

    evaluation.status = MLUtilityEvaluation.Status.RUNNING
    evaluation.error_message = ""
    evaluation.save(update_fields=["status", "error_message"])

    job = evaluation.generation_job
    try:
        if job.status != GenerationJob.Status.COMPLETED:
            raise ValueError(f"Generation job must be completed before ML utility evaluation (status: {job.status}).")

        if job.dataset is not None:
            source_path = settings.PROJECT_ROOT / job.dataset.file_path
            raw_df = pd.read_csv(source_path)
            training_df, _ = _apply_preprocessing(raw_df, job.dataset.preprocessing_config or {})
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
            model_df = training_df.drop(columns=id_cols, errors="ignore")
            overrides = {
                k: v for k, v in job.dataset.column_overrides.items()
                if k in model_df.columns and v != "id"
            }
        else:
            default_path = settings.PROJECT_ROOT / "data" / "processed" / "student_training_data.csv"
            training_df = pd.read_csv(default_path)
            is_student_case = True
            id_cols = ["student_id"]
            table_name = "student_records"
            model_df = training_df.drop(columns=id_cols, errors="ignore")
            overrides = {"year_of_study": "ordinal"}

        target_col = evaluation.target_column
        if target_col not in model_df.columns:
            raise ValueError(f"Target column '{target_col}' is not present in the modeling dataset.")

        if job.output_file:
            synth_path = settings.PROJECT_ROOT / job.output_file
            if synth_path.exists():
                synth_cols = pd.read_csv(synth_path, nrows=1).columns
                if target_col not in synth_cols:
                    raise ValueError(
                        f"Target column '{target_col}' is missing from the generated synthetic dataset."
                    )

        clean_real = model_df.dropna(subset=[target_col]).copy()
        if len(clean_real) < 20:
            raise ValueError(f"At least 20 non-missing rows are required to split and evaluate '{target_col}'.")

        seeds = (evaluation.trtr_metrics or {}).get("seeds") or [evaluation.random_seed]
        trtr_runs = []
        tstr_runs = []

        for seed in seeds:
            stratify_col = None
            if evaluation.task_type == MLUtilityEvaluation.TaskType.CLASSIFICATION:
                counts = clean_real[target_col].astype(str).value_counts()
                if counts.min() >= 2 and len(counts) >= 2:
                    stratify_col = clean_real[target_col].astype(str)

            r_train, r_test = train_test_split(
                clean_real,
                test_size=evaluation.test_size,
                random_state=seed,
                stratify=stratify_col,
            )

            trtr_runs.append(
                evaluate_generic_ml_task(
                    r_train,
                    r_test,
                    target_column=target_col,
                    task_type=evaluation.task_type,
                    algorithm=evaluation.algorithm,
                    identifier_columns=id_cols,
                    random_seed=seed,
                )
            )

            # Fit synthesizer strictly on r_train so r_test remains untouched (zero leakage)
            set_reproducible_seed(seed)
            split_meta = build_sdv_metadata(
                r_train,
                table_name=table_name,
                column_overrides={k: v for k, v in overrides.items() if k in r_train.columns and v != "id"},
            )
            synth = _build_synthesizer_factory(job)(split_meta)
            synth.fit({table_name: r_train})
            sampled = synth.sample(num_rows=len(r_train))
            split_synth_df = sampled[table_name] if isinstance(sampled, dict) else sampled
            if is_student_case:
                split_synth_df = apply_student_post_processing(split_synth_df)

            tstr_runs.append(
                evaluate_generic_ml_task(
                    split_synth_df,
                    r_test,
                    target_column=target_col,
                    task_type=evaluation.task_type,
                    algorithm=evaluation.algorithm,
                    identifier_columns=id_cols,
                    random_seed=seed,
                )
            )

        trtr_df = pd.DataFrame(trtr_runs)
        tstr_df = pd.DataFrame(tstr_runs)
        trtr_metrics = trtr_df.mean().round(4).to_dict()
        tstr_metrics = tstr_df.mean().round(4).to_dict()
        if len(seeds) > 1:
            for k, v in trtr_df.std().fillna(0).round(4).to_dict().items():
                trtr_metrics[f"{k}_std"] = v
            for k, v in tstr_df.std().fillna(0).round(4).to_dict().items():
                tstr_metrics[f"{k}_std"] = v
        trtr_metrics["seeds"] = seeds

        evaluation.trtr_metrics = trtr_metrics
        evaluation.tstr_metrics = tstr_metrics
        evaluation.status = MLUtilityEvaluation.Status.COMPLETED
        evaluation.completed_at = timezone.now()
    except Exception as exc:
        evaluation.status = MLUtilityEvaluation.Status.FAILED
        evaluation.error_message = str(exc)
        evaluation.completed_at = timezone.now()

    evaluation.save()
    return evaluation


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


def build_experiment_pdf_report(job: GenerationJob) -> bytes:
    """Generate a comprehensive 11-section PDF evaluation report for a completed GenerationJob."""

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    dataset_name = job.dataset.name if job.dataset else "Built-in Student Academic Dataset"
    dataset_desc = (job.dataset.description if job.dataset and job.dataset.description else "Student academic benchmark dataset.")

    elements = [
        Paragraph("Synthetic Tabular Data Research Evaluation Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph("1. Dataset Description & Quality Analysis", styles["Heading2"]),
        Paragraph(f"<b>Dataset:</b> {dataset_name} ({job.training_row_count} training rows)", styles["Normal"]),
        Paragraph(f"<b>Description:</b> {dataset_desc}", styles["Normal"]),
        Paragraph(f"<b>SHA-256 Fingerprint:</b> {job.dataset_fingerprint or 'N/A'}", styles["Normal"]),
        Spacer(1, 6),
        Paragraph("2. Preprocessing Decisions", styles["Heading2"]),
        Paragraph(f"<b>Decisions:</b> {job.preprocessing_decisions}", styles["Normal"]),
        Spacer(1, 6),
        Paragraph("3. Model Configuration & Generation Details", styles["Heading2"]),
        Paragraph(
            f"<b>Experiment ID:</b> {job.id} | <b>Model:</b> {job.get_model_type_display()} | "
            f"<b>SDV:</b> {job.sdv_version or 'N/A'} | <b>Seed:</b> {job.random_seed} | "
            f"<b>Rows:</b> {job.num_rows} | <b>Duration:</b> {job.duration_seconds or 0:.2f}s | "
            f"<b>Validation Passed:</b> {job.validation_passed}",
            styles["Normal"],
        ),
        Spacer(1, 10),
    ]

    eval_data = job.evaluation_json or {}
    for section_title, key in [
        ("4. Statistical Fidelity Results", "fidelity"),
        ("5. Privacy Risk Indicators (Empirical, Not Formal DP)", "privacy"),
    ]:
        section_dict = eval_data.get(key, {})
        if section_dict:
            elements.append(Paragraph(section_title, styles["Heading2"]))
            rows = [["Metric", "Value"]] + [[str(k), str(v)] for k, v in section_dict.items()]
            table = Table(rows, colWidths=[260, 180])
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B1426")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ]
                )
            )
            elements.append(table)
            elements.append(Spacer(1, 10))

    ml_util = eval_data.get("ml_utility", {})
    if ml_util and (ml_util.get("trtr") or ml_util.get("tstr")):
        elements.append(Paragraph("6. Downstream ML Utility (Leak-Free TRTR vs TSTR)", styles["Heading2"]))
        trtr = ml_util.get("trtr", {})
        tstr = ml_util.get("tstr", {})
        keys = sorted(set(trtr.keys()) | set(tstr.keys()))
        rows = [["Metric", "TRTR (Real Baseline)", "TSTR (Synthetic)"]] + [
            [k, str(trtr.get(k, "—")), str(tstr.get(k, "—"))] for k in keys
        ]
        table = Table(rows, colWidths=[180, 130, 130])
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            )
        )
        elements.append(table)
        elements.append(Spacer(1, 10))

    suitability = eval_data.get("suitability_assessment", {})
    if suitability:
        elements.append(Paragraph("7. Suitability Assessment & Limitations", styles["Heading2"]))
        for item in suitability.get("preserved_well", []):
            elements.append(Paragraph(f"• Preserved: {item}", styles["Normal"]))
        for item in suitability.get("not_preserved_well", []):
            elements.append(Paragraph(f"• Drift: {item}", styles["Normal"]))
        elements.append(Paragraph(f"<b>Privacy Note:</b> {suitability.get('privacy_assessment', '')}", styles["Normal"]))
        elements.append(Paragraph(f"<b>ML Utility Note:</b> {suitability.get('ml_utility_assessment', '')}", styles["Normal"]))

    doc.build(elements)
    return buffer.getvalue()
