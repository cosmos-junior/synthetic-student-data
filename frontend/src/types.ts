export type ModelType = "gaussian_copula" | "ctgan" | "tvae";

export interface UserProfile {
  id: number;
  username: string;
  email: string;
  full_name?: string;
  is_staff: boolean;
  date_joined: string;
}

export interface Workspace {
  id: string;
  name: string;
  description: string;
  dataset_count: number;
  experiment_count: number;
  created_at: string;
}

export interface ColumnProfile {
  name: string;
  detected_sdtype: string;
  pandas_dtype: string;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  is_constant?: boolean;
  has_invalid_numeric?: boolean;
  rare_category_count?: number;
  is_identifier: boolean;
  is_sensitive: boolean;
  stats?: {
    min: number | null;
    max: number | null;
    mean: number | null;
    median: number | null;
    std: number | null;
    outlier_count?: number;
    outlier_pct?: number;
    iqr_lower_bound?: number | null;
    iqr_upper_bound?: number | null;
    sample_outlier_values?: number[];
  };
  top_categories?: Record<string, number>;
}

export interface DatasetProfile {
  row_count: number;
  column_count: number;
  duplicate_rows: number;
  missing_count: number;
  missing_pct: number;
  numerical_columns: string[];
  categorical_columns: string[];
  boolean_columns: string[];
  datetime_columns: string[];
  constant_columns?: string[];
  invalid_numeric_columns?: string[];
  identifier_candidates: string[];
  sensitive_candidates: string[];
  quasi_identifier_candidates?: { column: string; reason: string }[];
  privacy_suggestion_reasons?: Record<string, Record<string, string>>;
  columns: ColumnProfile[];
  correlation_matrix: Record<string, Record<string, number>>;
  suitability?: {
    suitable_for_synthesis: boolean;
    modeling_column_count: number;
    notes: string[];
  };
}

export interface InstitutionalDataset {
  id: string;
  name: string;
  description: string;
  category: "student_academic" | "institutional_generic" | "research_benchmark";
  category_display: string;
  original_filename: string;
  file_size_bytes: number;
  file_sha256: string;
  row_count: number;
  column_count: number;
  authorization_confirmed: boolean;
  profile_json: DatasetProfile;
  metadata_json: Record<string, unknown>;
  column_overrides: Record<string, string>;
  preprocessing_config?: {
    missing_strategy?: "keep" | "drop_rows" | "impute_median_mode";
    excluded_columns?: string[];
    outlier_treatments?: OutlierTreatment[];
    category_standardisations?: CategoryStandardisation[];
    privacy_excluded_columns?: string[];
  };
  preprocessing_history?: { metadata_version: number; saved_at: string; config: Record<string, unknown> }[];
  metadata_version?: number;
  metadata_confirmed: boolean;
  validation_warnings: string[];
  quasi_identifier_columns: string[];
  sensitive_attribute_columns: string[];
  direct_identifier_columns: string[];
  owner_username: string;
  created_at: string;
  updated_at: string;
}

export interface OutlierTreatment {
  column: string;
  operation: "retain" | "remove_rows" | "cap";
  lower_bound?: number | null;
  upper_bound?: number | null;
}

export interface OutlierDetail {
  column: string;
  detection_method: string;
  lower_bound: number | null;
  upper_bound: number | null;
  outlier_count: number;
  outlier_pct: number;
  sample_values: number[];
  col_min: number | null;
  col_max: number | null;
}

export interface CategoryStandardisation {
  column: string;
  mapping: Record<string, string>;
}

export interface CategoryInconsistency {
  column: string;
  normalised_key: string;
  variants: { value: string; count: number }[];
  recommended: string;
  total_affected: number;
}

export interface DatasetPreview {
  dataset_id: string;
  total_rows: number;
  page: number;
  page_size: number;
  columns: string[];
  rows: Record<string, string | number | null>[];
}

export interface GenerationJobPayload {
  dataset?: string | null;
  model_type: ModelType;
  num_rows: number;
  epochs?: number;
  batch_size?: number;
  random_seed?: number;
  model_config?: Record<string, unknown>;
}

export interface GenerationJob {
  id: string;
  dataset: string | null;
  dataset_name: string;
  dataset_fingerprint: string;
  metadata_version: number;
  preprocessing_decisions?: Record<string, unknown>;
  preprocessing_config_snapshot?: Record<string, unknown>;
  privacy_config_snapshot?: {
    direct_identifier_columns?: string[];
    quasi_identifier_columns?: string[];
    sensitive_attribute_columns?: string[];
    excluded_columns?: string[];
  } | null;
  column_overrides_snapshot?: Record<string, string>;
  model_type: ModelType;
  model_type_display: string;
  num_rows: number;
  epochs: number;
  batch_size: number;
  random_seed: number;
  training_row_count: number;
  sdv_version: string;
  model_config: Record<string, unknown>;
  status:
    | "pending"
    | "queued"
    | "profiling"
    | "training"
    | "sampling"
    | "validating"
    | "evaluating"
    | "completed"
    | "failed"
    | "cancelled";
  output_file: string;
  validation_passed: boolean;
  validation_errors: string[];
  summary_stats: {
    num_records?: number;
    academic_status_counts?: Record<string, number>;
    programme_counts?: Record<string, number>;
  };
  evaluation_json: {
    evaluation_error?: string;
    fidelity?: Record<string, number | null>;
    privacy?: Record<string, unknown> & {
      disclosure_protection_columns?: {
        quasi_identifiers: string[];
        sensitive_attributes: string[];
      };
    };
    ml_utility?: {
      target_column?: string;
      regression_target?: string;
      trtr?: Record<string, number>;
      tstr?: Record<string, number>;
    };
    suitability_assessment?: {
      preserved_well?: string[];
      not_preserved_well?: string[];
      privacy_assessment?: string;
      ml_utility_assessment?: string;
      limitations?: string[];
    };
  };
  error_message: string;
  duration_seconds: number | null;
  fidelity_eval_version: string;
  privacy_eval_version: string;
  created_by_username: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface JobPreview {
  job_id: string;
  total_rows: number;
  columns: string[];
  rows: Record<string, string | number>[];
}

export interface EvaluationResult {
  id: number;
  model_name: string;
  quality_overall: number;
  column_shapes: number;
  column_pair_trends: number;
  data_validity: number;
  data_structure: number;
  new_row_synthesis: number | null;
  dcr_baseline_protection: number | null;
  disclosure_protection: number | null;
  dcr_mean: number | null;
  dcr_min: number | null;
  dcr_p05: number | null;
  exact_duplicate_rate: number | null;
  near_duplicate_rate: number | null;
  membership_inference_risk: number | null;
  privacy_risk_label: string;
  status_accuracy: number;
  status_macro_f1: number;
  final_score_r2: number;
  final_score_rmse: number;
  evaluated_at: string;
}

export interface ModelEvaluationRecord {
  id: string;
  job_id?: string;
  dataset: string | null;
  dataset_name: string;
  dataset_version: number;
  metadata_version?: number;
  dataset_fingerprint?: string;
  model_type?: ModelType | string;
  model_name: string;
  status?: string;
  training_row_count?: number;
  num_rows?: number;
  random_seed?: number;
  output_file?: string;
  evaluation_error?: string | null;
  fidelity?: Record<string, number | null> | null;
  privacy?: Record<string, number | string | null> | null;
  ml_utility?: Record<string, unknown> | null;
  suitability_assessment?: Record<string, unknown> | null;
  quality_overall: number | null;
  column_shapes: number | null;
  column_pair_trends: number | null;
  data_validity: number | null;
  data_structure: number | null;
  wasserstein_mean?: number | null;
  correlation_mae?: number | null;
  rare_category_preservation?: number | null;
  missing_value_similarity?: number | null;
  new_row_synthesis: number | null;
  dcr_baseline_protection: number | null;
  disclosure_protection: number | null;
  dcr_mean?: number | null;
  dcr_min?: number | null;
  dcr_p05?: number | null;
  exact_duplicate_rate?: number | null;
  near_duplicate_rate?: number | null;
  membership_inference_risk?: number | null;
  privacy_risk_label?: string;
  status_accuracy?: number | null;
  status_macro_f1?: number | null;
  final_score_r2?: number | null;
  final_score_rmse?: number | null;
  evaluated_at: string;
}

export interface MLTargetRecommendation {
  column: string;
  task_type: "classification" | "regression";
  unique_count: number;
  dtype: string;
}

export interface MLUtilityEvaluation {
  id: string;
  experiment_group: string;
  dataset: string | null;
  dataset_name: string;
  dataset_version: number;
  dataset_fingerprint: string;
  preprocessing_config: Record<string, unknown>;
  generation_job: string;
  model_name: string;
  target_column: string;
  task_type: "classification" | "regression";
  algorithm: string;
  test_size: number;
  random_seed: number;
  seeds: number[];
  successful_repetitions: number;
  trtr_metrics: Record<string, number | number[]>;
  tstr_metrics: Record<string, number>;
  status: "pending" | "running" | "completed" | "failed";
  error_message: string;
  created_at: string;
  completed_at: string | null;
}

export interface AuditLogEntry {
  id: number;
  username: string | null;
  action: string;
  resource_type: string;
  resource_id: string;
  details: Record<string, unknown>;
  created_at: string;
}

export interface DashboardSummary {
  total_datasets: number;
  total_experiments: number;
  completed_jobs: number;
  failed_jobs: number;
  latest_evaluations: EvaluationResult[];
  recent_experiments: GenerationJob[];
  recent_activity: AuditLogEntry[];
}
