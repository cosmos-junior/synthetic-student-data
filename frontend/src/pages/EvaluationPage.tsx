import { useEffect, useMemo, useRef } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { AlertTriangle, Info, RefreshCw } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { listDatasets, listJobs, listModelEvaluations, runDatasetEvaluations } from "../api";

const ACTIVE_STATUSES = new Set([
  "pending",
  "queued",
  "profiling",
  "training",
  "sampling",
  "validating",
  "evaluating",
]);

function toNumericOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function formatMetric(val: unknown, digits = 4): string {
  const num = toNumericOrNull(val);
  return num !== null ? num.toFixed(digits) : "N/A";
}

export function EvaluationPage({ token }: { token: string }) {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedDataset = searchParams.get("dataset") || "all";
  const selectedVersion = searchParams.get("version") || "all";
  const queryClient = useQueryClient();

  function updateFilters(nextDataset: string, nextVersion = "all") {
    const next = new URLSearchParams();
    if (nextDataset && nextDataset !== "all") next.set("dataset", nextDataset);
    if (nextVersion && nextVersion !== "all") next.set("version", nextVersion);
    setSearchParams(next, { replace: true });
  }

  const { data: datasets = [] } = useQuery({
    queryKey: ["datasets", ""],
    queryFn: () => listDatasets(token),
  });

  const { data: jobs = [] } = useQuery({
    queryKey: ["jobs"],
    queryFn: () => listJobs(token),
    refetchInterval: (query) => {
      const list = query.state.data ?? [];
      return list.some((j) => ACTIVE_STATUSES.has(j.status)) ? 3000 : false;
    },
  });

  const completedJobCount = useMemo(
    () => jobs.filter((j) => j.status === "completed").length,
    [jobs]
  );
  const prevCompletedCountRef = useRef<number | null>(null);

  useEffect(() => {
    if (
      prevCompletedCountRef.current !== null &&
      completedJobCount !== prevCompletedCountRef.current
    ) {
      void queryClient.invalidateQueries({ queryKey: ["evaluations"] });
    }
    prevCompletedCountRef.current = completedJobCount;
  }, [completedJobCount, queryClient]);

  const {
    data: evaluations = [],
    isLoading,
    isFetching,
    error: evalLoadError,
  } = useQuery({
    queryKey: ["evaluations", selectedDataset, selectedVersion],
    queryFn: () => listModelEvaluations(token, selectedDataset, selectedVersion),
    refetchOnMount: "always",
  });

  const reevaluateMutation = useMutation({
    mutationFn: () =>
      runDatasetEvaluations(token, {
        dataset: selectedDataset,
        dataset_version: selectedVersion,
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["evaluations"] });
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const versionOptions = useMemo(() => {
    const versions = new Set<number>();
    for (const ev of evaluations) {
      if (typeof ev.dataset_version === "number" && ev.dataset_version > 0) {
        versions.add(ev.dataset_version);
      }
    }
    const dsObj = datasets.find((d) => d.id === selectedDataset);
    if (dsObj?.metadata_version) {
      versions.add(dsObj.metadata_version);
    }
    if (selectedVersion !== "all") {
      const parsed = Number(selectedVersion);
      if (Number.isInteger(parsed) && parsed > 0) versions.add(parsed);
    }
    return Array.from(versions).sort((a, b) => b - a);
  }, [evaluations, datasets, selectedDataset, selectedVersion]);

  const normalizedRows = useMemo(
    () =>
      evaluations.map((e) => {
        const f = (e.fidelity ?? {}) as Record<string, unknown>;
        const jobId = String(e.job_id ?? e.id);
        const corrDetails = f.correlation_details as Record<string, unknown> | undefined;
        const missingDetails = f.missing_value_details as Record<string, unknown> | undefined;
        return {
          id: e.id,
          jobId,
          modelName: e.model_name,
          datasetName: e.dataset_name ?? "Dataset",
          datasetVersion: e.dataset_version ?? e.metadata_version ?? 1,
          trainingRows: e.training_row_count,
          numRows: e.num_rows,
          evaluationError: e.evaluation_error ?? null,
          label: `${e.model_name} (${jobId.slice(0, 6)})`,
          quality_overall: toNumericOrNull(e.quality_overall ?? f.quality_overall),
          column_shapes: toNumericOrNull(e.column_shapes ?? f.column_shapes),
          column_pair_trends: toNumericOrNull(e.column_pair_trends ?? f.column_pair_trends),
          data_validity: toNumericOrNull(e.data_validity ?? f.data_validity),
          wasserstein_mean: toNumericOrNull(e.wasserstein_mean ?? f.wasserstein_mean),
          wasserstein_applicable: f.wasserstein_applicable !== false,
          correlation_mae: toNumericOrNull(e.correlation_mae ?? f.correlation_mae),
          correlation_applicable: corrDetails ? corrDetails.applicable !== false : (e.correlation_mae !== null),
          rare_category_preservation: toNumericOrNull(
            e.rare_category_preservation ?? f.rare_category_preservation
          ),
          rare_category_applicable: f.rare_category_applicable !== false,
          missing_value_similarity: toNumericOrNull(
            e.missing_value_similarity ?? (missingDetails?.overall_similarity as number | undefined) ?? f.missing_value_similarity
          ),
          fidelity_eval_version: String(f.eval_version ?? ""),
        };
      }),
    [evaluations]
  );

  const evalErrors = useMemo(
    () =>
      normalizedRows
        .filter((r) => Boolean(r.evaluationError))
        .map((r) => `${r.modelName} (${r.jobId.slice(0, 6)}): ${r.evaluationError}`),
    [normalizedRows]
  );

  // Preserve null for unavailable metrics so missing values are excluded rather than plotted as 0
  const chartData = normalizedRows.map((r) => ({
    label: r.label,
    quality_overall: r.quality_overall,
    column_shapes: r.column_shapes,
    column_pair_trends: r.column_pair_trends,
  }));

  const hasQuality = chartData.some((d) => d.quality_overall !== null);
  const hasShapes = chartData.some((d) => d.column_shapes !== null);
  const hasPairs = chartData.some((d) => d.column_pair_trends !== null);
  const hasAnyChartMetric = hasQuality || hasShapes || hasPairs;

  const hasMissingMetrics = normalizedRows.some(
    (r) => r.quality_overall === null || r.evaluationError !== null
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Statistical Fidelity Evaluation</h1>
          <p className="text-sm text-slate-500">
            Experiment-scoped SDMetrics fidelity, Wasserstein distance, correlation MAE, and missingness results.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select Dataset"
            value={selectedDataset}
            onChange={(e) => updateFilters(e.target.value, "all")}
            className="px-3 py-2 rounded-lg border border-slate-300 bg-white text-sm"
          >
            <option value="all">All Your Completed Experiments</option>
            <option value="builtin">Built-in Student Academic Dataset</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.row_count} rows)
              </option>
            ))}
          </select>

          <select
            aria-label="Select Dataset Version"
            value={selectedVersion}
            onChange={(e) => updateFilters(selectedDataset, e.target.value)}
            className="px-3 py-2 rounded-lg border border-slate-300 bg-white text-sm"
          >
            <option value="all">All Versions</option>
            {versionOptions.map((v) => (
              <option key={v} value={String(v)}>
                v{v}
              </option>
            ))}
          </select>

          <button
            type="button"
            disabled={isFetching}
            onClick={() => void queryClient.invalidateQueries({ queryKey: ["evaluations"] })}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 cursor-pointer disabled:opacity-60"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isFetching ? "animate-spin" : ""}`} />
            Refresh
          </button>

          {hasMissingMetrics && (
            <button
              type="button"
              disabled={reevaluateMutation.isPending}
              onClick={() => reevaluateMutation.mutate()}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-teal-600 hover:bg-teal-700 text-xs font-semibold text-white cursor-pointer disabled:opacity-60"
            >
              {reevaluateMutation.isPending ? "Re-evaluating..." : "Re-evaluate Jobs"}
            </button>
          )}
        </div>
      </div>

      {evalLoadError && (
        <div role="alert" className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
          Failed to load model evaluations:{" "}
          {evalLoadError instanceof Error ? evalLoadError.message : "Unknown error"}
        </div>
      )}

      {evalErrors.length > 0 && (
        <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 text-xs space-y-1">
          <div className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0" />
            <span>
              Some completed generation jobs had incomplete evaluation metrics (displayed as N/A below). Click
              &quot;Re-evaluate Jobs&quot; to recompute from persisted CSV outputs.
            </span>
          </div>
          {evalErrors.map((msg) => (
            <div key={msg} className="pl-6 text-[11px] text-amber-800">
              {msg}
            </div>
          ))}
        </div>
      )}

      {hasAnyChartMetric && (
        <section className="bg-white rounded-xl border border-slate-200 p-5">
          <h2 className="text-base font-semibold text-slate-900 mb-4">Fidelity Comparison (Higher = Better)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                {hasQuality && (
                  <Bar dataKey="quality_overall" name="Overall Quality" fill="#0d9488" radius={[6, 6, 0, 0]} />
                )}
                {hasShapes && (
                  <Bar dataKey="column_shapes" name="Column Shapes" fill="#0f172a" radius={[6, 6, 0, 0]} />
                )}
                {hasPairs && (
                  <Bar dataKey="column_pair_trends" name="Column Pair Trends" fill="#64748b" radius={[6, 6, 0, 0]} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      <section className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase">
              <tr>
                <th className="px-4 py-3">Experiment / Model</th>
                <th className="px-4 py-3">Dataset (Version &amp; Rows)</th>
                <th className="px-4 py-3">Overall Quality</th>
                <th className="px-4 py-3">Column Shapes</th>
                <th className="px-4 py-3">Pair Trends</th>
                <th className="px-4 py-3">Data Validity</th>
                <th className="px-4 py-3">Wasserstein</th>
                <th className="px-4 py-3">Corr. MAE</th>
                <th className="px-4 py-3">Rare Cat.</th>
                <th className="px-4 py-3">Missing Sim.</th>
                <th className="px-4 py-3">Eval Ver.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {isLoading ? (
                <tr>
                  <td colSpan={11} className="px-4 py-6 text-slate-500">
                    Loading experiment evaluations...
                  </td>
                </tr>
              ) : normalizedRows.length === 0 ? (
                <tr>
                  <td colSpan={11} className="px-4 py-6 text-slate-500">
                    No completed experiments found for this dataset selection. Run an experiment in Generate Synthetic.
                  </td>
                </tr>
              ) : (
                normalizedRows.map((row) => (
                  <tr key={row.id}>
                    <td className="px-4 py-3 font-semibold text-slate-900">
                      {row.modelName} <span className="text-slate-400">({row.jobId.slice(0, 6)})</span>
                    </td>
                    <td className="px-4 py-3 text-slate-600">
                      {row.datasetName} · v{row.datasetVersion}
                      {row.trainingRows !== undefined && row.numRows !== undefined
                        ? ` (${row.trainingRows} → ${row.numRows})`
                        : ""}
                    </td>
                    <td className="px-4 py-3">{formatMetric(row.quality_overall)}</td>
                    <td className="px-4 py-3">{formatMetric(row.column_shapes)}</td>
                    <td className="px-4 py-3">{formatMetric(row.column_pair_trends)}</td>
                    <td className="px-4 py-3">{formatMetric(row.data_validity)}</td>
                    <td className="px-4 py-3">
                      {row.wasserstein_applicable === false
                        ? <span className="text-slate-400">N/A</span>
                        : formatMetric(row.wasserstein_mean)}
                    </td>
                    <td className="px-4 py-3">
                      {row.correlation_applicable === false
                        ? <span className="text-slate-400">N/A</span>
                        : formatMetric(row.correlation_mae)}
                    </td>
                    <td className="px-4 py-3">
                      {row.rare_category_applicable === false
                        ? <span className="text-slate-400">N/A</span>
                        : formatMetric(row.rare_category_preservation)}
                    </td>
                    <td className="px-4 py-3">{formatMetric(row.missing_value_similarity)}</td>
                    <td className="px-4 py-3 text-slate-400 text-[10px]">{row.fidelity_eval_version || "—"}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-slate-100 rounded-xl p-4 text-xs text-slate-700 flex items-start gap-2.5">
        <Info className="w-4 h-4 text-teal-600 shrink-0 mt-0.5" />
        <div>
          <strong>Metric Guide:</strong> <strong>Overall Quality</strong>, <strong>Column Shapes</strong>,{" "}
          <strong>Pair Trends</strong>, <strong>Data Validity</strong>, <strong>Rare Category Preservation</strong>, and{" "}
          <strong>Missing Similarity</strong> range from 0.0 to 1.0 (higher is closer to real training data).{" "}
          <strong>Normalized Wasserstein Distance</strong> and <strong>Correlation MAE</strong> measure distribution and
          correlation drift (lower is better; marked <em>N/A</em> when unavailable or fewer than 2 numerical columns
          exist).
        </div>
      </section>
    </div>
  );
}
