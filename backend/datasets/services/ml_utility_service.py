"""Leak-free TRTR vs TSTR ML utility evaluation service."""

import pandas as pd
from django.conf import settings
from django.utils import timezone
from sklearn.model_selection import train_test_split

from src.synthetic_data.evaluate_models import evaluate_generic_ml_task
from src.synthetic_data.generation_utils import (
    apply_student_post_processing,
    set_reproducible_seed,
)
from src.synthetic_data.profiling import build_sdv_metadata

from ..models import GenerationJob, InstitutionalDataset, MLUtilityEvaluation
from .generation_service import build_synthesizer_factory
from .preprocessing_service import apply_preprocessing_train_test


def run_ml_utility_evaluation(evaluation: MLUtilityEvaluation) -> MLUtilityEvaluation:
    """Run leak-free TRTR vs TSTR ML utility evaluation across one or more seeds."""

    evaluation.status = MLUtilityEvaluation.Status.RUNNING
    evaluation.error_message = ""
    evaluation.save(update_fields=["status", "error_message"])

    job = evaluation.generation_job
    try:
        if job.status != GenerationJob.Status.COMPLETED:
            raise ValueError(
                f"Generation job must be completed before ML utility evaluation (status: {job.status})."
            )

        if job.dataset is not None:
            source_path = settings.PROJECT_ROOT / job.dataset.file_path
            raw_df = pd.read_csv(source_path)
            prep_config = job.preprocessing_decisions or job.dataset.preprocessing_config or {}
            is_student_case = (
                job.dataset.category == InstitutionalDataset.Category.STUDENT_ACADEMIC
                and {"coursework_score", "exam_score", "final_score", "grade", "academic_status"}.issubset(
                    raw_df.columns
                )
            )
            id_cols = [
                col for col, sdtype in job.dataset.column_overrides.items()
                if sdtype == "id" and col in raw_df.columns
            ] or [c for c in job.dataset.profile_json.get("identifier_candidates", []) if c in raw_df.columns]
            table_name = "records"
            overrides = {
                k: v for k, v in job.dataset.column_overrides.items()
                if k in raw_df.columns and v != "id"
            }
        else:
            default_path = settings.PROJECT_ROOT / "data" / "processed" / "student_training_data.csv"
            raw_df = pd.read_csv(default_path)
            prep_config = {"missing_strategy": "keep", "excluded_columns": ["student_id"]}
            is_student_case = True
            id_cols = ["student_id"]
            table_name = "student_records"
            overrides = {"year_of_study": "ordinal"}

        target_col = evaluation.target_column
        excluded_cols = set(prep_config.get("excluded_columns", []))
        if target_col not in raw_df.columns or target_col in excluded_cols or target_col in id_cols:
            raise ValueError(f"Target column '{target_col}' is not present in the modeling dataset.")

        if job.output_file:
            synth_path = settings.PROJECT_ROOT / job.output_file
            if synth_path.exists():
                synth_cols = pd.read_csv(synth_path, nrows=1).columns
                if target_col not in synth_cols:
                    raise ValueError(
                        f"Target column '{target_col}' is missing from the generated synthetic dataset."
                    )

        clean_raw = raw_df.dropna(subset=[target_col]).copy()
        if len(clean_raw) < 20:
            raise ValueError(
                f"At least 20 non-missing rows are required to split and evaluate '{target_col}'."
            )

        seeds = evaluation.seeds or (evaluation.trtr_metrics or {}).get("seeds") or [evaluation.random_seed]
        trtr_runs = []
        tstr_runs = []

        for seed in seeds:
            stratify_col = None
            if evaluation.task_type == MLUtilityEvaluation.TaskType.CLASSIFICATION:
                counts = clean_raw[target_col].astype(str).value_counts()
                if counts.min() >= 2 and len(counts) >= 2:
                    stratify_col = clean_raw[target_col].astype(str)

            raw_train, raw_test = train_test_split(
                clean_raw,
                test_size=evaluation.test_size,
                random_state=seed,
                stratify=stratify_col,
            )

            # Fit imputation/preprocessing strictly on raw_train before transforming raw_test
            prep_train, prep_test = apply_preprocessing_train_test(raw_train, raw_test, prep_config)
            r_train = prep_train.drop(columns=id_cols, errors="ignore")
            r_test = prep_test.drop(columns=id_cols, errors="ignore")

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

            set_reproducible_seed(seed)
            split_meta = build_sdv_metadata(
                r_train,
                table_name=table_name,
                column_overrides={k: v for k, v in overrides.items() if k in r_train.columns and v != "id"},
            )
            synth = build_synthesizer_factory(job)(split_meta)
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

        evaluation.seeds = seeds
        evaluation.successful_repetitions = len(tstr_runs)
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
