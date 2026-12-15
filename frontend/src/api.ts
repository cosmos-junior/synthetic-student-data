import type {
  DashboardSummary,
  CategoryInconsistency,
  CategoryStandardisation,
  DatasetPreview,
  EvaluationResult,
  GenerationJob,
  GenerationJobPayload,
  InstitutionalDataset,
  JobPreview,
  MLTargetRecommendation,
  MLUtilityEvaluation,
  ModelEvaluationRecord,
  ModelType,
  OutlierDetail,
  OutlierTreatment,
  UserProfile,
  Workspace,
} from "./types";

export const API_BASE =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000/api";
export const AUTH_EXPIRED_EVENT = "synthlab:auth-expired";
export const COOKIE_AUTH_TOKEN = "cookie-session";

let csrfToken: string | null = null;

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
    public readonly code?: string
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function extractValidationMessage(payload: unknown): string | null {
  if (!payload || typeof payload !== "object") return null;
  const data = payload as Record<string, unknown>;

  if (typeof data.detail === "string") return data.detail;
  if (typeof data.message === "string") return data.message;
  if (Array.isArray(data.non_field_errors)) {
    return data.non_field_errors.filter((v) => typeof v === "string").join(" ");
  }

  const messages: string[] = [];
  for (const [field, value] of Object.entries(data)) {
    if (field === "detail" || field === "message") continue;
    const entries = Array.isArray(value) ? value : [value];
    for (const entry of entries) {
      if (typeof entry === "string") {
        messages.push(field === "non_field_errors" ? entry : `${field.replace(/_/g, " ")}: ${entry}`);
      }
    }
  }
  return messages.length ? messages.join(" ") : null;
}

function safeStatusMessage(status: number): string {
  switch (status) {
    case 400: return "Some of the information provided is invalid. Review the fields and try again.";
    case 401: return "Your session may have expired. Please sign in again.";
    case 403: return "You do not have permission to perform this action.";
    case 404: return "The requested resource could not be found.";
    case 408: return "The request took too long. Please try again.";
    case 413: return "The uploaded file is too large. Choose a smaller file and try again.";
    case 415: return "This file format is not supported.";
    case 422: return "The submitted information could not be processed. Please review it and try again.";
    case 429: return "Too many requests. Please wait a moment and try again.";
    case 500:
    case 502:
    case 503:
    case 504: return "Something went wrong on our server. Please try again later.";
    default: return status >= 500
      ? "Something went wrong on our server. Please try again later."
      : `We couldn't complete your request (HTTP ${status}). Please try again.`;
  }
}

async function createApiError(response: Response): Promise<ApiError> {
  const fallback = safeStatusMessage(response.status);
  const contentType = response.headers.get("content-type")?.toLowerCase() ?? "";

  // Never expose HTML pages, Django debug tracebacks, or arbitrary server output.
  if (!contentType.includes("json")) {
    return new ApiError(fallback, response.status, "HTTP_ERROR");
  }

  try {
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      throw new ApiError("The server returned an unexpected response. Please try again.", response.status, "INVALID_RESPONSE");
    }
    const validationMessage = response.status < 500
      ? extractValidationMessage(payload)
      : null;
    return new ApiError(validationMessage || fallback, response.status, "HTTP_ERROR");
  } catch {
    return new ApiError(fallback, response.status, "HTTP_ERROR");
  }
}

async function ensureCsrfToken(): Promise<string> {
  if (csrfToken) return csrfToken;

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/auth/csrf/`, { credentials: "include" });
  } catch {
    throw new ApiError(
      "Unable to connect to SynthLab. Check your internet or server connection and try again.",
      0,
      "NETWORK_ERROR"
    );
  }
  if (!response.ok) throw await createApiError(response);

  const payload: unknown = await response.json();
  if (
    !payload ||
    typeof payload !== "object" ||
    typeof (payload as Record<string, unknown>).csrf_token !== "string"
  ) {
    throw new ApiError("The server returned an unexpected response. Please try again.", response.status, "INVALID_RESPONSE");
  }
  csrfToken = (payload as { csrf_token: string }).csrf_token;
  return csrfToken;
}

async function request<T>(
  path: string,
  token: string | null,
  options: RequestInit = {}
): Promise<T> {
  const isFormData = options.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(isFormData ? {} : { "Content-Type": "application/json" }),
    ...(options.headers as Record<string, string> | undefined),
  };
  const isCookieAuth = token === COOKIE_AUTH_TOKEN;
  if (token && !isCookieAuth) {
    headers.Authorization = `Token ${token}`;
  }
  const method = (options.method ?? "GET").toUpperCase();
  if ((!token || isCookieAuth) && !["GET", "HEAD", "OPTIONS", "TRACE"].includes(method)) {
    headers["X-CSRFToken"] = await ensureCsrfToken();
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
      credentials: "include",
    });
  } catch {
    throw new ApiError(
      "Unable to connect to SynthLab. Check your internet or server connection and try again.",
      0,
      "NETWORK_ERROR"
    );
  }

  if (!response.ok) {
    if (response.status === 401 && token && typeof window !== "undefined") {
      window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
    }
    throw await createApiError(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError(
      "The server returned an unexpected response. Please try again.",
      response.status,
      "INVALID_RESPONSE"
    );
  }
}

export async function login(
  identifier: string,
  password: string,
  rememberMe = true
): Promise<{ expires_at: string; user: UserProfile }> {
  return request<{ expires_at: string; user: UserProfile }>("/auth/login/", null, {
    method: "POST",
    body: JSON.stringify({ identifier, password, remember_me: rememberMe }),
  });
}

export async function registerUser(payload: {
  full_name: string;
  username: string;
  email: string;
  password: string;
  confirm_password: string;
  terms_accepted: boolean;
}): Promise<{ expires_at: string; user: UserProfile }> {
  return request<{ expires_at: string; user: UserProfile }>("/auth/register/", null, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function changePassword(
  token: string,
  payload: {
    current_password: string;
    new_password: string;
    confirm_password: string;
    remember_me: boolean;
  }
): Promise<{ detail: string; expires_at: string }> {
  return request<{ detail: string; expires_at: string }>("/auth/change-password/", token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function refreshAuthToken(
  token: string,
  rememberMe: boolean
): Promise<{ expires_at: string }> {
  return request<{ expires_at: string }>("/auth/refresh/", token, {
    method: "POST",
    body: JSON.stringify({ remember_me: rememberMe }),
  });
}

export function listWorkspaces(token: string): Promise<Workspace[]> {
  return request<Workspace[]>("/workspaces/", token);
}

export function createWorkspace(
  token: string,
  payload: { name: string; description?: string }
): Promise<Workspace> {
  return request<Workspace>("/workspaces/", token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function logoutUser(token: string): Promise<{ detail: string }> {
  return request<{ detail: string }>("/auth/logout/", token, { method: "POST" });
}

export function fetchProfile(token: string): Promise<UserProfile> {
  return request<UserProfile>("/auth/me/", token);
}

export function fetchDashboardSummary(token: string): Promise<DashboardSummary> {
  return request<DashboardSummary>("/dashboard/summary/", token);
}

export function listDatasets(token: string, search = ""): Promise<InstitutionalDataset[]> {
  const q = search ? `?search=${encodeURIComponent(search)}` : "";
  return request<InstitutionalDataset[]>(`/datasets/${q}`, token);
}

export function uploadDataset(
  token: string,
  formData: FormData
): Promise<InstitutionalDataset> {
  return request<InstitutionalDataset>("/datasets/", token, {
    method: "POST",
    body: formData,
  });
}

export function deleteDataset(token: string, datasetId: string): Promise<void> {
  return request<void>(`/datasets/${datasetId}/`, token, { method: "DELETE" });
}

export function previewDataset(
  token: string,
  datasetId: string,
  params: { page?: number; pageSize?: number; search?: string; sortBy?: string; sortDir?: string }
): Promise<DatasetPreview> {
  const sp = new URLSearchParams();
  if (params.page) sp.set("page", String(params.page));
  if (params.pageSize) sp.set("page_size", String(params.pageSize));
  if (params.search) sp.set("search", params.search);
  if (params.sortBy) sp.set("sort_by", params.sortBy);
  if (params.sortDir) sp.set("sort_dir", params.sortDir);
  return request<DatasetPreview>(`/datasets/${datasetId}/preview/?${sp.toString()}`, token);
}

export function confirmDatasetMetadata(
  token: string,
  datasetId: string,
  columnOverrides: Record<string, string>,
  preprocessingConfig: Record<string, unknown> = {},
  quasiIdentifierColumns: string[] = [],
  sensitiveAttributeColumns: string[] = [],
  outlierTreatments: OutlierTreatment[] = [],
  categoryStandardisations: CategoryStandardisation[] = [],
  directIdentifierColumns: string[] = [],
  metadataVersion?: number,
  privacyExcludedColumns: string[] = []
): Promise<InstitutionalDataset> {
  return request<InstitutionalDataset>(`/datasets/${datasetId}/confirm-metadata/`, token, {
    method: "POST",
    body: JSON.stringify({
      column_overrides: columnOverrides,
      preprocessing_config: preprocessingConfig,
      quasi_identifier_columns: quasiIdentifierColumns,
      sensitive_attribute_columns: sensitiveAttributeColumns,
      direct_identifier_columns: directIdentifierColumns,
      privacy_excluded_columns: privacyExcludedColumns,
      metadata_version: metadataVersion,
      outlier_treatments: outlierTreatments,
      category_standardisations: categoryStandardisations,
    }),
  });
}

export function fetchOutlierDetails(
  token: string,
  datasetId: string
): Promise<{ dataset_id: string; outliers: OutlierDetail[] }> {
  return request<{ dataset_id: string; outliers: OutlierDetail[] }>(
    `/datasets/${datasetId}/outlier-details/`,
    token
  );
}

export function fetchCategoryInconsistencies(
  token: string,
  datasetId: string
): Promise<{ dataset_id: string; inconsistencies: CategoryInconsistency[] }> {
  return request<{ dataset_id: string; inconsistencies: CategoryInconsistency[] }>(
    `/datasets/${datasetId}/category-inconsistencies/`,
    token
  );
}

export function listJobs(token: string): Promise<GenerationJob[]> {
  return request<GenerationJob[]>("/jobs/", token);
}

export function createJob(token: string, payload: GenerationJobPayload): Promise<GenerationJob> {
  return request<GenerationJob>("/jobs/", token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function createBatchJobs(
  token: string,
  payload: Omit<GenerationJobPayload, "model_type"> & { model_types: ModelType[] }
): Promise<GenerationJob[]> {
  return request<GenerationJob[]>("/jobs/batch/", token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function rerunJob(token: string, jobId: string): Promise<GenerationJob> {
  return request<GenerationJob>(`/jobs/${jobId}/rerun/`, token, { method: "POST" });
}

export function cancelJob(token: string, jobId: string): Promise<GenerationJob> {
  return request<GenerationJob>(`/jobs/${jobId}/cancel/`, token, { method: "POST" });
}

export function deleteJob(token: string, jobId: string): Promise<void> {
  return request<void>(`/jobs/${jobId}/`, token, { method: "DELETE" });
}

export function previewJob(token: string, jobId: string, limit = 10): Promise<JobPreview> {
  return request<JobPreview>(`/jobs/${jobId}/preview/?limit=${limit}`, token);
}

async function downloadBinary(token: string, path: string, filename: string): Promise<void> {
  let response: Response;
  try {
    const headers: Record<string, string> = {};
    if (token !== COOKIE_AUTH_TOKEN) headers.Authorization = `Token ${token}`;
    response = await fetch(`${API_BASE}${path}`, {
      headers,
      credentials: "include",
    });
  } catch {
    throw new ApiError(
      "Unable to connect to SynthLab. Check your internet or server connection and try again.",
      0,
      "NETWORK_ERROR"
    );
  }
  if (!response.ok) {
    if (response.status === 401 && typeof window !== "undefined") {
      window.dispatchEvent(new Event(AUTH_EXPIRED_EVENT));
    }
    throw await createApiError(response);
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

export function downloadJobCsv(token: string, jobId: string, filename: string): Promise<void> {
  return downloadBinary(token, `/jobs/${jobId}/download/`, filename);
}

export function downloadJobPdf(token: string, jobId: string, filename: string): Promise<void> {
  return downloadBinary(token, `/jobs/${jobId}/report-pdf/`, filename);
}

export function listEvaluations(token: string): Promise<EvaluationResult[]> {
  return request<EvaluationResult[]>("/evaluations/", token);
}

export function listModelEvaluations(
  token: string,
  datasetId?: string,
  datasetVersion?: string
): Promise<ModelEvaluationRecord[]> {
  const sp = new URLSearchParams();
  if (datasetId) sp.set("dataset", datasetId);
  if (datasetVersion && datasetVersion !== "all") sp.set("dataset_version", datasetVersion);
  const query = sp.toString() ? `?${sp.toString()}` : "?dataset=all";
  return request<ModelEvaluationRecord[]>(`/evaluations/${query}`, token);
}

export function runEvaluations(token: string): Promise<EvaluationResult[]> {
  return request<EvaluationResult[]>("/evaluations/run/", token, { method: "POST" });
}

export function runDatasetEvaluations(
  token: string,
  payload: { dataset?: string; dataset_version?: string; job_ids?: string[] }
): Promise<ModelEvaluationRecord[]> {
  return request<ModelEvaluationRecord[]>("/evaluations/run/", token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listMlUtilityEvaluations(
  token: string,
  datasetId?: string
): Promise<MLUtilityEvaluation[]> {
  const q = datasetId ? `?dataset=${encodeURIComponent(datasetId)}` : "";
  return request<MLUtilityEvaluation[]>(`/ml-utility/${q}`, token);
}

export function fetchMlTargetRecommendations(
  token: string,
  datasetId?: string
): Promise<{ dataset_id: string; targets: MLTargetRecommendation[] }> {
  const q = datasetId ? `?dataset=${encodeURIComponent(datasetId)}` : "";
  return request<{ dataset_id: string; targets: MLTargetRecommendation[] }>(
    `/ml-utility/targets/${q}`,
    token
  );
}

export function runMlUtilityEvaluation(
  token: string,
  payload: {
    job_ids: string[];
    target_column: string;
    task_type: "classification" | "regression";
    algorithm: string;
    random_seed: number;
    seeds?: number[];
    test_size?: number;
  }
): Promise<MLUtilityEvaluation[]> {
  return request<MLUtilityEvaluation[]>("/ml-utility/run/", token, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
