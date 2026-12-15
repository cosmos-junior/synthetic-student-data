import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { AlertTriangle, CheckCircle2, Search } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import {
  confirmDatasetMetadata,
  fetchCategoryInconsistencies,
  fetchOutlierDetails,
  listDatasets,
  previewDataset,
} from "../api";
import { ReadinessAssessmentCard } from "../components/datasets/ReadinessAssessmentCard";
import type { CategoryStandardisation, DatasetProfile, OutlierTreatment } from "../types";

const SDTYPE_OPTIONS = ["numerical", "categorical", "ordinal", "datetime", "boolean", "id"];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNonNegativeInteger(value: unknown): value is number {
  return Number.isInteger(value) && Number(value) >= 0;
}

function isDatasetProfile(profile: unknown): profile is DatasetProfile {
  if (!isRecord(profile)) return false;

  if (
    !isNonNegativeInteger(profile.row_count) ||
    !isNonNegativeInteger(profile.column_count) ||
    !isNonNegativeInteger(profile.duplicate_rows) ||
    profile.duplicate_rows > profile.row_count ||
    !isNonNegativeInteger(profile.missing_count) ||
    profile.missing_count > profile.row_count * profile.column_count ||
    !Number.isFinite(profile.missing_pct) ||
    Number(profile.missing_pct) < 0 ||
    Number(profile.missing_pct) > 100
  ) {
    return false;
  }

  const stringArrayFields = [
    "numerical_columns",
    "categorical_columns",
    "boolean_columns",
    "datetime_columns",
    "identifier_candidates",
    "sensitive_candidates",
  ];
  if (
    !stringArrayFields.every(
      (field) =>
        Array.isArray(profile[field]) &&
        profile[field].every((value) => typeof value === "string")
    )
  ) {
    return false;
  }

  const optionalStringArrayFields = [
    "constant_columns",
    "invalid_numeric_columns",
  ];
  if (
    !optionalStringArrayFields.every(
      (field) =>
        profile[field] === undefined ||
        (Array.isArray(profile[field]) &&
          profile[field].every((value) => typeof value === "string"))
    )
  ) {
    return false;
  }

  if (
    !Array.isArray(profile.columns) ||
    profile.columns.length !== profile.column_count ||
    !profile.columns.every(
      (column) =>
        isRecord(column) &&
        typeof column.name === "string" &&
        typeof column.detected_sdtype === "string" &&
        typeof column.pandas_dtype === "string" &&
        isNonNegativeInteger(column.missing_count) &&
        Number.isFinite(column.missing_pct) &&
        isNonNegativeInteger(column.unique_count) &&
        Number(column.missing_pct) >= 0 &&
        Number(column.missing_pct) <= 100 &&
        typeof column.is_identifier === "boolean" &&
        typeof column.is_sensitive === "boolean" &&
        (column.is_constant === undefined ||
          typeof column.is_constant === "boolean") &&
        (column.has_invalid_numeric === undefined ||
          typeof column.has_invalid_numeric === "boolean")
    )
  ) {
    return false;
  }
  if (
    profile.columns.some(
      (column) =>
        isRecord(column) &&
        (Number(column.missing_count) > Number(profile.row_count) ||
          Number(column.unique_count) > Number(profile.row_count))
    )
  ) {
    return false;
  }

  if (!isRecord(profile.correlation_matrix)) return false;
  if (
    profile.quasi_identifier_candidates !== undefined &&
    (!Array.isArray(profile.quasi_identifier_candidates) ||
      !profile.quasi_identifier_candidates.every(
        (candidate) =>
          isRecord(candidate) &&
          typeof candidate.column === "string" &&
          typeof candidate.reason === "string"
      ))
  ) {
    return false;
  }

  return true;
}

export function DatasetExplorerPage({ token }: { token: string }) {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedId = searchParams.get("dataset") ?? "";
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [sortBy, setSortBy] = useState("");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [missingStrategy, setMissingStrategy] = useState<"keep" | "drop_rows" | "impute_median_mode">("keep");
  const [excludedCols, setExcludedCols] = useState<string[]>([]);
  const [directIdCols, setDirectIdCols] = useState<string[]>([]);
  const [quasiIdCols, setQuasiIdCols] = useState<string[]>([]);
  const [sensitiveCols, setSensitiveCols] = useState<string[]>([]);
  const [privacyExcludedCols, setPrivacyExcludedCols] = useState<string[]>([]);
  const [outlierTreatments, setOutlierTreatments] = useState<Record<string, OutlierTreatment>>({});
  const [categoryDecisions, setCategoryDecisions] = useState<
    Record<string, { accepted: boolean; canonical: string }>
  >({});
  const [confirmMsg, setConfirmMsg] = useState<string | null>(null);
  const [confirmErr, setConfirmErr] = useState<string | null>(null);
  const queryClient = useQueryClient();

  const {
    data: datasets = [],
    isLoading: datasetsLoading,
    isError: datasetsError,
  } = useQuery({
    queryKey: ["datasets", ""],
    queryFn: () => listDatasets(token),
  });

  const activeDataset = datasets.find((d) => d.id === selectedId) ?? datasets[0] ?? null;
  const profileAvailable = Boolean(
    activeDataset && isDatasetProfile(activeDataset.profile_json)
  );

  useEffect(() => {
    if (activeDataset) {
      setOverrides(activeDataset.column_overrides ?? {});
      setMissingStrategy(activeDataset.preprocessing_config?.missing_strategy ?? "keep");
      setExcludedCols(activeDataset.preprocessing_config?.excluded_columns ?? []);
      setDirectIdCols(
        activeDataset.direct_identifier_columns?.length
          ? activeDataset.direct_identifier_columns
          : Object.entries(activeDataset.column_overrides ?? {})
              .filter(([, sdtype]) => sdtype === "id")
              .map(([column]) => column)
      );
      setQuasiIdCols(activeDataset.quasi_identifier_columns ?? []);
      setSensitiveCols(activeDataset.sensitive_attribute_columns ?? []);
      setPrivacyExcludedCols(activeDataset.preprocessing_config?.privacy_excluded_columns ?? []);
      setOutlierTreatments(
        Object.fromEntries(
          (activeDataset.preprocessing_config?.outlier_treatments ?? []).map((treatment) => [
            treatment.column,
            treatment,
          ])
        )
      );
      setCategoryDecisions({});
    }
  }, [activeDataset?.id]);

  const { data: outlierData } = useQuery({
    queryKey: ["dataset-outliers", activeDataset?.id],
    queryFn: () => fetchOutlierDetails(token, activeDataset!.id),
    enabled: profileAvailable,
  });

  const { data: categoryData } = useQuery({
    queryKey: ["dataset-category-inconsistencies", activeDataset?.id],
    queryFn: () => fetchCategoryInconsistencies(token, activeDataset!.id),
    enabled: profileAvailable,
  });

  useEffect(() => {
    if (!activeDataset || !categoryData) return;
    setCategoryDecisions((previous) => {
      const next = { ...previous };
      for (const candidate of categoryData.inconsistencies) {
        const key = JSON.stringify([candidate.column, candidate.normalised_key]);
        if (next[key]) continue;
        const saved = activeDataset.preprocessing_config?.category_standardisations?.find(
          (rule) => rule.column === candidate.column
        );
        const mappedValues = saved
          ? candidate.variants.map((variant) => saved.mapping[variant.value]).filter(Boolean)
          : [];
        next[key] = {
          accepted: mappedValues.length > 0,
          canonical: mappedValues[0] ?? candidate.recommended,
        };
      }
      return next;
    });
  }, [activeDataset?.id, categoryData]);

  const { data: preview, isLoading: previewLoading } = useQuery({
    queryKey: ["dataset-preview", activeDataset?.id, page, search, sortBy, sortDir],
    queryFn: () =>
      previewDataset(token, activeDataset!.id, {
        page,
        pageSize: 15,
        search,
        sortBy,
        sortDir,
      }),
    enabled: profileAvailable,
  });

  const confirmMutation = useMutation({
    mutationFn: () => {
      const previousRules = activeDataset!.preprocessing_config?.category_standardisations ?? [];
      const mergedMappings = new Map<string, Record<string, string>>();
      previousRules.forEach((rule) => mergedMappings.set(rule.column, { ...rule.mapping }));
      for (const candidate of categoryData?.inconsistencies ?? []) {
        const key = JSON.stringify([candidate.column, candidate.normalised_key]);
        const mapping = mergedMappings.get(candidate.column) ?? {};
        candidate.variants.forEach(({ value }) => delete mapping[value]);
        const decision = categoryDecisions[key];
        if (decision?.accepted) {
          candidate.variants.forEach(({ value }) => {
            if (value !== decision.canonical) mapping[value] = decision.canonical;
          });
        }
        mergedMappings.set(candidate.column, mapping);
      }
      const categoryStandardisations: CategoryStandardisation[] = Array.from(mergedMappings)
        .map(([column, mapping]) => ({ column, mapping }))
        .filter((rule) => Object.keys(rule.mapping).length > 0);

      const treatments: OutlierTreatment[] = (outlierData?.outliers ?? []).map((outlier) => {
        const saved = activeDataset!.preprocessing_config?.outlier_treatments?.find(
          (item) => item.column === outlier.column
        );
        return (
          outlierTreatments[outlier.column] ??
          saved ?? {
            column: outlier.column,
            operation: "retain",
            lower_bound: outlier.lower_bound,
            upper_bound: outlier.upper_bound,
          }
        );
      });
      const detectedColumns = new Set((outlierData?.outliers ?? []).map((item) => item.column));
      (activeDataset!.preprocessing_config?.outlier_treatments ?? []).forEach((treatment) => {
        if (!detectedColumns.has(treatment.column)) treatments.push(treatment);
      });

      return confirmDatasetMetadata(
        token,
        activeDataset!.id,
        overrides,
        {
          ...(activeDataset!.preprocessing_config ?? {}),
          missing_strategy: missingStrategy,
          excluded_columns: excludedCols,
          privacy_excluded_columns: privacyExcludedCols,
        },
        quasiIdCols,
        sensitiveCols,
        treatments,
        categoryStandardisations,
        directIdCols,
        activeDataset!.metadata_version ?? 1,
        privacyExcludedCols
      );
    },
    onSuccess: () => {
      setConfirmErr(null);
      setConfirmMsg("Dataset privacy and preprocessing settings saved.");
      void queryClient.invalidateQueries({ queryKey: ["datasets"] });
    },
    onError: (err) => {
      setConfirmMsg(null);
      setConfirmErr(err instanceof Error ? err.message : "Failed to save metadata.");
    },
  });

  if (datasetsLoading && datasets.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600">
        Loading datasets...
      </div>
    );
  }

  if (datasetsError && datasets.length === 0) {
    return (
      <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-800">
        Dataset profiles could not be loaded. Please try again later.
      </div>
    );
  }

  if (!activeDataset) {
    return (
      <div className="bg-white rounded-xl border border-slate-200 p-6 text-sm text-slate-600">
        No uploaded datasets found. Upload a CSV dataset first to explore records, profiles, and metadata.
      </div>
    );
  }

  const datasetHeader = (
    <div className="flex flex-wrap items-center justify-between gap-4">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Dataset Explorer</h1>
        <p className="text-sm text-slate-500">
          Review metadata, privacy roles, and user-controlled preprocessing for this dataset version.
        </p>
      </div>
      <select
        value={activeDataset.id}
        onChange={(e) => {
          setSearchParams({ dataset: e.target.value });
          setPage(1);
          setConfirmMsg(null);
          setConfirmErr(null);
        }}
        className="px-3 py-2 rounded-lg border border-slate-300 bg-white text-sm"
      >
        {datasets.map((d) => (
          <option key={d.id} value={d.id}>
            {d.name} ({d.row_count} rows)
          </option>
        ))}
      </select>
    </div>
  );

  if (!isDatasetProfile(activeDataset.profile_json)) {
    return (
      <div className="space-y-6">
        {datasetHeader}
        <div
          role="status"
          className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
        >
          Profiling information is missing or incomplete for this dataset. The
          readiness assessment and profile-based exploration are unavailable.
          Re-upload or re-profile the dataset to restore these details.
        </div>
      </div>
    );
  }

  const profile = activeDataset.profile_json;
  const totalPages = preview ? Math.max(1, Math.ceil(preview.total_rows / preview.page_size)) : 1;
  const missingChartData = profile.columns.map((c) => ({
    name: c.name,
    missing_pct: c.missing_pct,
    outliers: c.stats?.outlier_count ?? 0,
  }));

  const toggleRole = (
    column: string,
    role: "direct" | "quasi" | "sensitive" | "excluded" | "privacy-excluded",
    checked: boolean
  ) => {
    if (role === "excluded") {
      setExcludedCols((current) => checked ? [...current.filter((item) => item !== column), column] : current.filter((item) => item !== column));
      if (checked) {
        setDirectIdCols((current) => current.filter((item) => item !== column));
        setQuasiIdCols((current) => current.filter((item) => item !== column));
        setSensitiveCols((current) => current.filter((item) => item !== column));
        setPrivacyExcludedCols((current) => current.filter((item) => item !== column));
        setOverrides((current) => ({
          ...current,
          [column]: profile.columns.find((item) => item.name === column)?.detected_sdtype === "id"
            ? "categorical"
            : profile.columns.find((item) => item.name === column)?.detected_sdtype ?? "categorical",
        }));
      }
      return;
    }

    if (role === "privacy-excluded") {
      setPrivacyExcludedCols((current) =>
        checked ? [...current.filter((item) => item !== column), column] : current.filter((item) => item !== column)
      );
      if (checked) {
        setDirectIdCols((current) => current.filter((item) => item !== column));
        setQuasiIdCols((current) => current.filter((item) => item !== column));
        setSensitiveCols((current) => current.filter((item) => item !== column));
        if (overrides[column] === "id") {
          setOverrides((current) => ({ ...current, [column]: "categorical" }));
        }
      }
      return;
    }

    setExcludedCols((current) => current.filter((item) => item !== column));
    setPrivacyExcludedCols((current) => current.filter((item) => item !== column));
    if (role === "direct") {
      setDirectIdCols((current) => checked ? [...current.filter((item) => item !== column), column] : current.filter((item) => item !== column));
      setOverrides((current) => ({
        ...current,
        [column]: checked
          ? "id"
          : (profile.columns.find((item) => item.name === column)?.detected_sdtype === "id"
              ? "categorical"
              : profile.columns.find((item) => item.name === column)?.detected_sdtype ?? "categorical"),
      }));
      if (checked) {
        setQuasiIdCols((current) => current.filter((item) => item !== column));
        setSensitiveCols((current) => current.filter((item) => item !== column));
      }
    } else if (role === "quasi") {
      setQuasiIdCols((current) => checked ? [...current.filter((item) => item !== column), column] : current.filter((item) => item !== column));
      if (checked) {
        setDirectIdCols((current) => current.filter((item) => item !== column));
        setSensitiveCols((current) => current.filter((item) => item !== column));
        if (overrides[column] === "id") {
          setOverrides((current) => ({ ...current, [column]: "categorical" }));
        }
      }
    } else {
      setSensitiveCols((current) => checked ? [...current.filter((item) => item !== column), column] : current.filter((item) => item !== column));
      if (checked) {
        setDirectIdCols((current) => current.filter((item) => item !== column));
        setQuasiIdCols((current) => current.filter((item) => item !== column));
        if (overrides[column] === "id") {
          setOverrides((current) => ({ ...current, [column]: "categorical" }));
        }
      }
    }
  };

  return (
    <div className="space-y-6">
      {datasetHeader}

      {activeDataset.validation_warnings.length > 0 && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
          <AlertTriangle className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
          <ul className="space-y-1 list-disc pl-4">
            {activeDataset.validation_warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <div className="text-xs text-slate-500">Rows</div>
          <div className="text-xl font-bold">{profile.row_count}</div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <div className="text-xs text-slate-500">Columns</div>
          <div className="text-xl font-bold">{profile.column_count}</div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <div className="text-xs text-slate-500">Duplicate Rows</div>
          <div className="text-xl font-bold">{profile.duplicate_rows}</div>
        </div>
        <div className="bg-white rounded-xl border border-slate-200 p-4">
          <div className="text-xs text-slate-500">Missing Cells</div>
          <div className="text-xl font-bold">
            {profile.missing_count} ({profile.missing_pct}%)
          </div>
        </div>
      </div>

      <ReadinessAssessmentCard
        key={activeDataset.id}
        profile={profile}
        datasetId={activeDataset.id}
      />

      <section className="bg-white rounded-xl border border-slate-200 p-5">
        <h2 className="text-base font-semibold text-slate-900 mb-3">Data Quality: Missing % &amp; Outlier Counts</h2>
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={missingChartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="missing_pct" name="Missing %" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              <Bar dataKey="outliers" name="IQR Outliers" fill="#0d9488" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              SDV Metadata &amp; Preprocessing (v{activeDataset.metadata_version ?? 1})
            </h2>
            <p className="text-xs text-slate-500">
              Original uploaded CSV is preserved; preprocessing applies only to the modeling copy.
            </p>
          </div>
          <button
            type="button"
            onClick={() => confirmMutation.mutate()}
            disabled={confirmMutation.isPending}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-xs font-semibold cursor-pointer"
          >
            <CheckCircle2 className="w-4 h-4" />
            {confirmMutation.isPending ? "Saving..." : "Save Dataset Configuration"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4 p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs">
          <label className="font-semibold text-slate-700">Missing-Value Treatment:</label>
          <select
            value={missingStrategy}
            onChange={(e) => setMissingStrategy(e.target.value as "keep" | "drop_rows" | "impute_median_mode")}
            className="px-2.5 py-1.5 rounded border border-slate-300 bg-white"
          >
            <option value="keep">Keep as-is (let SDV model missingness)</option>
            <option value="impute_median_mode">Impute (Median for numeric, Mode for categorical)</option>
            <option value="drop_rows">Drop rows containing missing values</option>
          </select>
        </div>

        <section className="rounded-lg border border-slate-200 p-4 space-y-3">
          <div>
            <h3 className="font-semibold text-slate-900">Privacy Configuration</h3>
            <p className="text-xs text-slate-500">
              Suggestions use identifier/name profiling and moderate-cardinality rules. Review each choice; selected roles must be distinct.
            </p>
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-700">Quasi-identifiers</h4>
              {profile.columns.map((col) => {
                const suggestion = profile.quasi_identifier_candidates?.find((item) => item.column === col.name);
                return (
                  <label key={`qi-${col.name}`} className="flex items-start gap-2 text-xs">
                    <input
                      type="checkbox"
                      checked={quasiIdCols.includes(col.name)}
                      disabled={excludedCols.includes(col.name) || privacyExcludedCols.includes(col.name) || directIdCols.includes(col.name)}
                      onChange={(event) => toggleRole(col.name, "quasi", event.target.checked)}
                    />
                    <span>
                      <span className="font-medium">{col.name}</span>
                      {suggestion && <span className="block text-slate-500">{suggestion.reason}</span>}
                    </span>
                  </label>
                );
              })}
            </div>
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-700">Sensitive attributes</h4>
              {profile.columns.map((col) => (
                <label key={`sensitive-${col.name}`} className="flex items-start gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={sensitiveCols.includes(col.name)}
                    disabled={excludedCols.includes(col.name) || privacyExcludedCols.includes(col.name) || directIdCols.includes(col.name) || quasiIdCols.includes(col.name)}
                    onChange={(event) => toggleRole(col.name, "sensitive", event.target.checked)}
                  />
                  <span>
                    <span className="font-medium">{col.name}</span>
                    {profile.sensitive_candidates.includes(col.name) && (
                      <span className="block text-slate-500">Suggested by a broad sensitive-term name rule; verify for this dataset.</span>
                    )}
                  </span>
                </label>
              ))}
            </div>
          </div>
          <p className="text-xs text-slate-500">
            Direct identifiers are excluded from synthesizer inputs. DisclosureProtection uses only the selected quasi-identifiers and sensitive attributes remaining after preprocessing.
          </p>
          <div className="border-t border-slate-200 pt-3">
            <h4 className="mb-2 text-xs font-semibold text-slate-700">Exclude from privacy evaluation</h4>
            <div className="grid gap-2 sm:grid-cols-2">
              {profile.columns.map((col) => (
                <label key={`privacy-excluded-${col.name}`} className="flex items-center gap-2 text-xs">
                  <input
                    type="checkbox"
                    aria-label={`Exclude ${col.name} from privacy evaluation`}
                    checked={privacyExcludedCols.includes(col.name)}
                    disabled={excludedCols.includes(col.name) || directIdCols.includes(col.name) || quasiIdCols.includes(col.name) || sensitiveCols.includes(col.name)}
                    onChange={(event) => toggleRole(col.name, "privacy-excluded", event.target.checked)}
                  />
                  <span>{col.name}</span>
                </label>
              ))}
            </div>
          </div>
        </section>

        {confirmMsg && (
          <div className="p-2.5 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 text-xs">
            {confirmMsg}
          </div>
        )}
        {confirmErr && (
          <div className="p-2.5 rounded-lg bg-red-50 border border-red-200 text-red-700 text-xs">{confirmErr}</div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase">
              <tr>
                <th className="px-3 py-2">Exclude</th>
                <th className="px-3 py-2">Direct ID</th>
                <th className="px-3 py-2">Column</th>
                <th className="px-3 py-2">SDV Type</th>
                <th className="px-3 py-2">Unique</th>
                <th className="px-3 py-2">Missing</th>
                <th className="px-3 py-2">Flags</th>
                <th className="px-3 py-2">Summary Stats</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {profile.columns.map((col) => (
                <tr key={col.name}>
                  <td className="px-3 py-2">
                    <input
                      type="checkbox"
                      aria-label={`Exclude column ${col.name}`}
                      checked={excludedCols.includes(col.name)}
                      onChange={(e) => toggleRole(col.name, "excluded", e.target.checked)}
                    />
                  </td>
                  <td className="px-3 py-2">
                    <input
                      type="checkbox"
                      aria-label={`Direct identifier ${col.name}`}
                      checked={directIdCols.includes(col.name)}
                      disabled={excludedCols.includes(col.name) || privacyExcludedCols.includes(col.name)}
                      onChange={(e) => toggleRole(col.name, "direct", e.target.checked)}
                    />
                  </td>
                  <td className="px-3 py-2 font-medium text-slate-900">{col.name}</td>
                  <td className="px-3 py-2">
                    <select
                      value={overrides[col.name] ?? col.detected_sdtype}
                      onChange={(e) => {
                        setOverrides((prev) => ({ ...prev, [col.name]: e.target.value }));
                        if (e.target.value === "id") {
                          toggleRole(col.name, "direct", true);
                        } else if (directIdCols.includes(col.name)) {
                          setDirectIdCols((current) => current.filter((item) => item !== col.name));
                        }
                      }}
                      className="px-2 py-1 border border-slate-200 rounded bg-white"
                    >
                      {SDTYPE_OPTIONS.map((t) => (
                        <option key={t} value={t}>
                          {t}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="px-3 py-2">{col.unique_count}</td>
                  <td className="px-3 py-2">
                    {col.missing_count} ({col.missing_pct}%)
                  </td>
                  <td className="px-3 py-2 space-x-1">
                    {col.is_identifier && (
                      <span className="px-1.5 py-0.5 rounded bg-purple-50 text-purple-700 font-medium">ID</span>
                    )}
                    {col.is_sensitive && (
                      <span className="px-1.5 py-0.5 rounded bg-amber-50 text-amber-700 font-medium">Sensitive</span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-slate-500">
                    {col.stats
                      ? `min ${col.stats.min} · mean ${col.stats.mean} · max ${col.stats.max} (outliers: ${
                          col.stats.outlier_count ?? 0
                        })`
                      : col.top_categories
                      ? Object.keys(col.top_categories).slice(0, 3).join(", ")
                      : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Outlier Review</h2>
          <p className="text-xs text-slate-500">IQR outliers are retained unless you explicitly choose a treatment. Original uploaded data is unchanged.</p>
        </div>
        {(outlierData?.outliers ?? []).length === 0 ? (
          <p className="text-xs text-slate-500">No numeric outliers were identified in the current profile.</p>
        ) : (
          <div className="space-y-3">
            {outlierData!.outliers.map((outlier) => {
              const treatment = outlierTreatments[outlier.column] ?? {
                column: outlier.column,
                operation: "retain" as const,
                lower_bound: outlier.lower_bound,
                upper_bound: outlier.upper_bound,
              };
              return (
                <div key={outlier.column} className="grid gap-3 rounded-lg border border-slate-200 p-3 text-xs md:grid-cols-2">
                  <div className="space-y-1">
                    <div className="font-semibold text-slate-900">{outlier.column} · {outlier.detection_method}</div>
                    <div>Affected: {outlier.outlier_count} ({outlier.outlier_pct}%)</div>
                    <div>Profile bounds: {outlier.lower_bound ?? "—"} to {outlier.upper_bound ?? "—"}</div>
                    <div className="text-slate-500">Representative values: {outlier.sample_values.join(", ") || "—"}</div>
                  </div>
                  <div className="flex flex-wrap items-end gap-2">
                    <label className="space-y-1">
                      <span className="block">Operation</span>
                      <select
                        aria-label={`Outlier operation ${outlier.column}`}
                        value={treatment.operation}
                        onChange={(event) =>
                          setOutlierTreatments((current) => ({
                            ...current,
                            [outlier.column]: { ...treatment, operation: event.target.value as OutlierTreatment["operation"] },
                          }))
                        }
                        className="block rounded border border-slate-300 bg-white px-2 py-1.5"
                      >
                        <option value="retain">Retain</option>
                        <option value="remove_rows">Remove affected records</option>
                        <option value="cap">Cap values</option>
                      </select>
                    </label>
                    {(treatment.operation === "cap" || treatment.operation === "remove_rows") && (
                      <>
                        <label className="space-y-1">
                          <span className="block">Lower boundary</span>
                          <input
                            type="number"
                            value={treatment.lower_bound ?? ""}
                            onChange={(event) =>
                              setOutlierTreatments((current) => ({
                                ...current,
                                [outlier.column]: { ...treatment, lower_bound: event.target.value === "" ? null : Number(event.target.value) },
                              }))
                            }
                            className="block w-28 rounded border border-slate-300 px-2 py-1.5"
                          />
                        </label>
                        <label className="space-y-1">
                          <span className="block">Upper boundary</span>
                          <input
                            type="number"
                            value={treatment.upper_bound ?? ""}
                            onChange={(event) =>
                              setOutlierTreatments((current) => ({
                                ...current,
                                [outlier.column]: { ...treatment, upper_bound: event.target.value === "" ? null : Number(event.target.value) },
                              }))
                            }
                            className="block w-28 rounded border border-slate-300 px-2 py-1.5"
                          />
                        </label>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Category Standardisation</h2>
          <p className="text-xs text-slate-500">Only case/whitespace variants are suggested. The most frequent spelling is recommended; no categories are merged until you accept a reviewed mapping.</p>
        </div>
        {(categoryData?.inconsistencies ?? []).length === 0 ? (
          <p className="text-xs text-slate-500">No likely case or whitespace inconsistencies were identified.</p>
        ) : (
          <div className="space-y-3">
            {categoryData!.inconsistencies.map((candidate) => {
              const key = JSON.stringify([candidate.column, candidate.normalised_key]);
              const decision = categoryDecisions[key] ?? { accepted: false, canonical: candidate.recommended };
              return (
                <div key={key} className="flex flex-col gap-3 rounded-lg border border-slate-200 p-3 text-xs md:flex-row md:items-center md:justify-between">
                  <div>
                    <div className="font-semibold text-slate-900">{candidate.column} · {candidate.total_affected} values</div>
                    <div className="text-slate-600">
                      {candidate.variants.map((variant) => `${JSON.stringify(variant.value)} (${variant.count})`).join(" · ")}
                    </div>
                  </div>
                  <div className="flex flex-wrap items-end gap-2">
                    <label className="space-y-1">
                      <span className="block">Standard representation</span>
                      <input
                        aria-label={`Standard value ${key}`}
                        value={decision.canonical}
                        onChange={(event) =>
                          setCategoryDecisions((current) => ({
                            ...current,
                            [key]: { ...decision, canonical: event.target.value },
                          }))
                        }
                        className="block min-w-36 rounded border border-slate-300 px-2 py-1.5"
                      />
                    </label>
                    <button
                      type="button"
                      aria-pressed={decision.accepted}
                      onClick={() =>
                        setCategoryDecisions((current) => ({
                          ...current,
                          [key]: { ...decision, accepted: true },
                        }))
                      }
                      className={`rounded px-3 py-1.5 font-semibold ${decision.accepted ? "bg-emerald-100 text-emerald-800" : "border border-slate-300 text-slate-700"}`}
                    >
                      Accept
                    </button>
                    <button
                      type="button"
                      aria-pressed={!decision.accepted}
                      onClick={() =>
                        setCategoryDecisions((current) => ({
                          ...current,
                          [key]: { ...decision, accepted: false },
                        }))
                      }
                      className={`rounded px-3 py-1.5 font-semibold ${!decision.accepted ? "bg-slate-100 text-slate-700" : "border border-slate-300 text-slate-700"}`}
                    >
                      Reject
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-base font-semibold text-slate-900">Paginated Record Explorer</h2>
          <div className="flex items-center gap-2 border border-slate-200 rounded-lg px-3 py-1.5">
            <Search className="w-4 h-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Filter rows..."
              className="text-xs focus:outline-none"
            />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                {(preview?.columns ?? []).map((col) => (
                  <th
                    key={col}
                    onClick={() => {
                      if (sortBy === col) {
                        setSortDir((d) => (d === "asc" ? "desc" : "asc"));
                      } else {
                        setSortBy(col);
                        setSortDir("asc");
                      }
                    }}
                    className="px-3 py-2 cursor-pointer hover:bg-slate-100 whitespace-nowrap"
                  >
                    {col} {sortBy === col ? (sortDir === "asc" ? "↑" : "↓") : ""}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {previewLoading ? (
                <tr>
                  <td className="px-3 py-4 text-slate-500">Loading rows...</td>
                </tr>
              ) : (
                (preview?.rows ?? []).map((row, idx) => (
                  <tr key={idx}>
                    {(preview?.columns ?? []).map((col) => (
                      <td key={col} className="px-3 py-2 whitespace-nowrap">
                        {row[col] === null || row[col] === undefined ? "—" : String(row[col])}
                      </td>
                    ))}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        <div className="flex items-center justify-between text-xs text-slate-500">
          <span>
            Page {page} of {totalPages} ({preview?.total_rows ?? 0} matching rows)
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => p - 1)}
              className="px-3 py-1 rounded border border-slate-200 disabled:opacity-50"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => p + 1)}
              className="px-3 py-1 rounded border border-slate-200 disabled:opacity-50"
            >
              Next
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
