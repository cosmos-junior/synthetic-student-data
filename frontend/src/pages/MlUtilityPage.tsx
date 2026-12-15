import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Info, Play } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import {
  fetchMlTargetRecommendations,
  listDatasets,
  listJobs,
  listMlUtilityEvaluations,
  runMlUtilityEvaluation,
} from "../api";
import type { MLUtilityEvaluation } from "../types";
import { assessUtilityGroupCompatibility } from "../utils/experimentComparison";
import {
  compareUtilityMetric,
  formatMeanAndStd,
  formatMetricDifference,
  getAvailableUtilityMetrics,
  getEvaluationSeeds,
  getUtilityMetrics,
  numericMetric,
  summarizeUtilityMetric,
  type UtilityMetric,
} from "../utils/mlUtilityAnalysis";

const SEED_PRESETS: Record<string, number[]> = {
  "1": [42],
  "2": [42, 7],
  "3": [42, 7, 101],
};

function formatWithStd(meanVal: unknown, stdVal: unknown): string {
  return formatMeanAndStd(meanVal, stdVal);
}

function describeUtilityMetric(evaluation: MLUtilityEvaluation, metric: UtilityMetric): string {
  const comparison = compareUtilityMetric(evaluation, metric);
  return comparison.interpretation;
}

function getErrorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Unknown error";
}

export function MlUtilityPage({ token }: { token: string }) {
  const [selectedDataset, setSelectedDataset] = useState<string>("builtin");
  const [selectedJobIds, setSelectedJobIds] = useState<string[]>([]);
  const [targetColumn, setTargetColumn] = useState<string>("");
  const [taskType, setTaskType] = useState<"classification" | "regression">("regression");
  const [algorithm, setAlgorithm] = useState<string>("random_forest");
  const [seedPreset, setSeedPreset] = useState<string>("2");
  const [selectedGroup, setSelectedGroup] = useState<string>("");
  const [runError, setRunError] = useState<string | null>(null);
  const queryClient = useQueryClient();

  const {
    data: datasets = [],
    isError: datasetsError,
    error: datasetsLoadError,
  } = useQuery({
    queryKey: ["datasets", ""],
    queryFn: () => listDatasets(token),
  });

  useEffect(() => {
    if (selectedDataset === "builtin" && datasets.length > 0) {
      setSelectedDataset(datasets[0].id);
    }
  }, [datasets.length]);

  const {
    data: jobs = [],
    isError: jobsError,
    error: jobsLoadError,
  } = useQuery({
    queryKey: ["jobs"],
    queryFn: () => listJobs(token),
  });

  const datasetJobs = jobs.filter((j) => {
    if (j.status !== "completed") return false;
    if (selectedDataset === "builtin") return j.dataset === null;
    return j.dataset === selectedDataset;
  });

  useEffect(() => {
    setSelectedJobIds(datasetJobs.map((j) => j.id));
  }, [selectedDataset, jobs.length]);

  const {
    data: targetInfo,
    isError: targetsError,
    error: targetsLoadError,
  } = useQuery({
    queryKey: ["ml-targets", selectedDataset],
    queryFn: () => fetchMlTargetRecommendations(token, selectedDataset),
  });

  const recommendedTargets = targetInfo?.targets ?? [];

  useEffect(() => {
    if (recommendedTargets.length > 0 && !recommendedTargets.some((t) => t.column === targetColumn)) {
      setTargetColumn(recommendedTargets[0].column);
      setTaskType(recommendedTargets[0].task_type);
    }
  }, [selectedDataset, recommendedTargets.length]);

  const {
    data: evaluations = [],
    isLoading: evalsLoading,
    isError: evalsError,
    error: evalsLoadError,
  } = useQuery({
    queryKey: ["ml-utility-evals", selectedDataset],
    queryFn: () => listMlUtilityEvaluations(token, selectedDataset),
    refetchInterval: (query) => {
      const list = query.state.data ?? [];
      const hasActive = list.some((e) => e.status === "pending" || e.status === "running");
      return hasActive ? 3000 : false;
    },
  });

  const compatibleGroups = useMemo(() => {
    const map = new Map<
      string,
      { id: string; label: string; target: string; task: string; algo: string; seeds: number[]; version: number }
    >();
    for (const ev of evaluations) {
      if (!map.has(ev.experiment_group)) {
        const seedsList = getEvaluationSeeds(ev) ?? [];
        map.set(ev.experiment_group, {
          id: ev.experiment_group,
          target: ev.target_column,
          task: ev.task_type,
          algo: ev.algorithm,
          seeds: seedsList,
          version: ev.dataset_version,
          label: `${ev.target_column} (${ev.task_type} · ${ev.algorithm} · v${ev.dataset_version} · seeds [${seedsList.join(
            ","
          )}])`,
        });
      }
    }
    return Array.from(map.values());
  }, [evaluations]);

  const activeGroupId =
    selectedGroup && compatibleGroups.some((g) => g.id === selectedGroup)
      ? selectedGroup
      : compatibleGroups[0]?.id ?? "";

  const runMutation = useMutation({
    mutationFn: () => {
      const seeds = SEED_PRESETS[seedPreset] ?? [42];
      return runMlUtilityEvaluation(token, {
        job_ids: selectedJobIds,
        target_column: targetColumn,
        task_type: taskType,
        algorithm,
        random_seed: seeds[0],
        seeds,
      });
    },
    onSuccess: (created) => {
      setRunError(null);
      if (created.length > 0 && created[0].experiment_group) {
        setSelectedGroup(created[0].experiment_group);
      }
      void queryClient.invalidateQueries({ queryKey: ["ml-utility-evals", selectedDataset] });
    },
    onError: (err) => {
      setRunError(err instanceof Error ? err.message : "Failed to run ML utility evaluation.");
    },
  });

  const groupEvals = activeGroupId ? evaluations.filter((e) => e.experiment_group === activeGroupId) : [];
  const completedGroupEvals = groupEvals.filter((e) => e.status === "completed");
  const failedGroupEvals = groupEvals.filter((e) => e.status === "failed");
  const groupCompatibilityIssues = useMemo(
    () => groupEvals.length > 1 ? assessUtilityGroupCompatibility(groupEvals) : [],
    [groupEvals]
  );
  const activeTaskType = groupEvals[0]?.task_type ?? taskType;
  const availableMetrics = useMemo(
    () =>
      groupCompatibilityIssues.length === 0
        ? getAvailableUtilityMetrics(completedGroupEvals)
        : [],
    [completedGroupEvals, groupCompatibilityIssues]
  );
  const [chartMetricKey, setChartMetricKey] = useState("");
  const chartMetric =
    availableMetrics.find((metric) => metric.key === chartMetricKey) ??
    availableMetrics[0] ??
    null;
  const chartData = chartMetric
    ? completedGroupEvals.map((evaluation) => ({
        label: `${evaluation.model_name} (${evaluation.generation_job.slice(0, 6)})`,
        trtr: numericMetric(evaluation.trtr_metrics?.[chartMetric.key]),
        tstr: numericMetric(evaluation.tstr_metrics?.[chartMetric.key]),
      }))
    : [];
  const hasTrtrChartValues = chartData.some((row) => row.trtr !== null);
  const hasTstrChartValues = chartData.some((row) => row.tstr !== null);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Downstream ML Utility (TRTR vs. TSTR)</h1>
        <p className="text-sm text-slate-500">
          Controlled TSTR evaluation retrains each selected synthesizer strictly on the real training split across
          repeated random seeds and evaluates on the untouched real test partition (distinct from evaluating an exported
          full-data CSV).
        </p>
      </div>

      {datasetsError && (
        <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          Dataset list could not be loaded: {getErrorMessage(datasetsLoadError)}
        </div>
      )}
      {jobsError && (
        <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          Generation experiments could not be loaded: {getErrorMessage(jobsLoadError)}
        </div>
      )}
      {targetsError && (
        <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          ML targets could not be loaded: {getErrorMessage(targetsLoadError)}
        </div>
      )}
      {evalsError && (
        <div role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          Saved ML utility evaluations could not be loaded: {getErrorMessage(evalsLoadError)}
        </div>
      )}

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">Configure ML Utility Experiment Group</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <label htmlFor="ml-dataset" className="block text-xs font-medium text-slate-600 mb-1">
              Dataset
            </label>
            <select
              id="ml-dataset"
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="w-full px-3 py-2 rounded-lg border border-slate-300 bg-white text-sm"
            >
              <option value="builtin">Built-in Student Academic Dataset</option>
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.row_count} rows · v{d.metadata_version ?? 1})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="ml-target" className="block text-xs font-medium text-slate-600 mb-1">
              Target Column
            </label>
            <select
              id="ml-target"
              value={targetColumn}
              onChange={(e) => {
                const col = e.target.value;
                setTargetColumn(col);
                const rec = recommendedTargets.find((t) => t.column === col);
                if (rec) setTaskType(rec.task_type);
              }}
              className="w-full px-3 py-2 rounded-lg border border-slate-300 bg-white text-sm"
            >
              {recommendedTargets.length === 0 ? (
                <option value="">No suitable target columns</option>
              ) : (
                recommendedTargets.map((t) => (
                  <option key={t.column} value={t.column}>
                    {t.column} ({t.task_type})
                  </option>
                ))
              )}
            </select>
          </div>

          <div>
            <label htmlFor="ml-task" className="block text-xs font-medium text-slate-600 mb-1">
              Task Type
            </label>
            <select
              id="ml-task"
              value={taskType}
              onChange={(e) => {
                const next = e.target.value as "classification" | "regression";
                setTaskType(next);
                setAlgorithm("random_forest");
              }}
              className="w-full px-3 py-2 rounded-lg border border-slate-300 bg-white text-sm"
            >
              <option value="regression">Regression</option>
              <option value="classification">Classification</option>
            </select>
          </div>

          <div>
            <label htmlFor="ml-algo" className="block text-xs font-medium text-slate-600 mb-1">
              Algorithm &amp; Repetitions
            </label>
            <div className="flex gap-2">
              <select
                id="ml-algo"
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value)}
                className="flex-1 px-2.5 py-2 rounded-lg border border-slate-300 bg-white text-sm"
              >
                <option value="random_forest">Random Forest</option>
                {taskType === "classification" ? (
                  <option value="logistic_regression">Logistic Regression</option>
                ) : (
                  <option value="ridge">Ridge Regression</option>
                )}
                <option value="gradient_boosting">Gradient Boosting</option>
              </select>
              <select
                aria-label="Seed Repetitions"
                value={seedPreset}
                onChange={(e) => setSeedPreset(e.target.value)}
                className="w-28 px-2 py-2 rounded-lg border border-slate-300 bg-white text-xs"
              >
                <option value="1">1 seed</option>
                <option value="2">2 seeds</option>
                <option value="3">3 seeds</option>
              </select>
            </div>
          </div>
        </div>

        <div>
          <span className="block text-xs font-medium text-slate-600 mb-1.5">
            Select Compatible Generation Experiments ({datasetJobs.length} available)
          </span>
          {datasetJobs.length === 0 ? (
            <p className="text-xs text-amber-700 bg-amber-50 border border-amber-200 rounded-lg p-2.5">
              No completed generation jobs found for this dataset yet. Generate synthetic data first.
            </p>
          ) : (
            <div className="flex flex-wrap gap-2">
              {datasetJobs.map((j) => {
                const checked = selectedJobIds.includes(j.id);
                return (
                  <label
                    key={j.id}
                    className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs cursor-pointer ${
                      checked ? "bg-teal-50 border-teal-500 text-teal-900 font-medium" : "bg-white border-slate-200"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(e) =>
                        setSelectedJobIds((prev) =>
                          e.target.checked ? [...prev, j.id] : prev.filter((id) => id !== j.id)
                        )
                      }
                    />
                    <span>
                      {j.model_type_display} ({j.id.slice(0, 6)} · v{j.metadata_version})
                    </span>
                  </label>
                );
              })}
            </div>
          )}
        </div>

        {runError && (
          <div role="alert" className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-700 text-xs">
            {runError}
          </div>
        )}

        <button
          type="button"
          disabled={runMutation.isPending || selectedJobIds.length === 0 || !targetColumn}
          onClick={() => runMutation.mutate()}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-sm font-semibold disabled:opacity-60 cursor-pointer"
        >
          <Play className="w-4 h-4" />
          {runMutation.isPending ? "Running TRTR vs TSTR Evaluation..." : "Run ML Utility Evaluation"}
        </button>
      </section>

      {compatibleGroups.length > 0 && (
        <section className="bg-white rounded-xl border border-slate-200 p-4 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs font-semibold text-slate-700">
            Experiment Comparison Group (Strictly Compatible Settings Only):
          </div>
          <select
            aria-label="Experiment Group"
            value={activeGroupId}
            onChange={(e) => setSelectedGroup(e.target.value)}
            className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white text-xs"
          >
            {compatibleGroups.map((g) => (
              <option key={g.id} value={g.id}>
                {g.label}
              </option>
            ))}
          </select>
        </section>
      )}

      {failedGroupEvals.length > 0 && (
        <section className="space-y-2">
          {failedGroupEvals.map((fe) => (
            <div key={fe.id} className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-xs">
              <strong>
                {fe.model_name} ({fe.target_column}, {fe.task_type}) failed:
              </strong>{" "}
              {fe.error_message}
            </div>
          ))}
        </section>
      )}

      {groupEvals.length > 0 && (
        <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Selected evaluation summary</h2>
            <p className="mt-1 text-xs text-slate-600">
              {groupEvals[0].dataset_name} · target <strong>{groupEvals[0].target_column}</strong> ·{" "}
              {groupEvals[0].task_type} · {groupEvals[0].algorithm} · dataset version{" "}
              {groupEvals[0].dataset_version}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Evaluation group {groupEvals[0].experiment_group} · test split{" "}
              {Number.isFinite(groupEvals[0].test_size)
                ? `${(groupEvals[0].test_size * 100).toFixed(0)}%`
                : "N/A"}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
            <p>
              <strong>TRTR baseline</strong> trains on the real training split and tests on held-out real data.
              <strong> TSTR</strong> trains on synthetic data generated for that split and tests on the same held-out
              real data.
            </p>
          </div>

          {groupCompatibilityIssues.length > 0 && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <div>
                <strong>Group settings are incomplete or inconsistent.</strong>
                <ul className="mt-1 list-inside list-disc">
                  {groupCompatibilityIssues.map((issue) => <li key={issue}>{issue}</li>)}
                </ul>
                Individual saved results remain visible, but group-wide model comparisons are suppressed.
              </div>
            </div>
          )}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {groupEvals.map((evaluation) => {
              const seeds = getEvaluationSeeds(evaluation);
              const requested = seeds?.length ?? null;
              const successful = Number.isInteger(evaluation.successful_repetitions)
                ? evaluation.successful_repetitions
                : null;
              const partial =
                evaluation.status === "completed" &&
                requested !== null &&
                successful !== null &&
                successful < requested;

              return (
                <article key={evaluation.id} className="rounded-lg border border-slate-200 p-3 text-xs">
                  <h3 className="font-semibold text-slate-900">
                    {evaluation.model_name} · job {evaluation.generation_job.slice(0, 8)}
                  </h3>
                  <p className="mt-1 text-slate-600">
                    Requested repetitions: {requested ?? "N/A"} · Successful: {successful ?? "N/A"}
                    {requested !== null && successful !== null && ` (${successful}/${requested})`}
                    {requested !== null && successful !== null && ` · ${successful}/${requested} (${evaluation.algorithm})`}
                  </p>
                  <p className="mt-1 text-slate-600">
                    Seeds: {seeds?.length ? seeds.join(", ") : "N/A"}
                  </p>
                  <p className="mt-1 text-slate-600">
                    Status: {partial ? "Completed with incomplete repetitions" : evaluation.status}
                  </p>
                  {evaluation.status === "failed" && evaluation.error_message && (
                    <p className="mt-1 text-rose-700">{evaluation.error_message}</p>
                  )}
                </article>
              );
            })}
          </div>
        </section>
      )}

      {completedGroupEvals.length > 0 && (
        <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">TRTR vs TSTR metric comparison</h2>
              <p className="mt-1 text-xs text-slate-500">
                The chart compares one selected metric at a time; missing values are omitted rather than plotted as zero.
              </p>
            </div>
            {availableMetrics.length > 0 && (
              <div>
                <label htmlFor="utility-chart-metric" className="mb-1 block text-xs font-medium text-slate-600">
                  Chart metric
                </label>
                <select
                  id="utility-chart-metric"
                  value={chartMetric?.key ?? ""}
                  onChange={(event) => setChartMetricKey(event.target.value)}
                  className="min-w-44 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
                >
                  {availableMetrics.map((metric) => (
                    <option key={metric.key} value={metric.key}>{metric.label}</option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {availableMetrics.length === 0 ? (
            <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
              {groupCompatibilityIssues.length > 0
                ? "The chart is withheld because group settings are inconsistent. Individual metric results remain available below."
                : "No numeric metrics are available for this completed evaluation group. Missing values are shown as N/A in the result table."}
            </p>
          ) : chartMetric && chartData.length > 0 ? (
            <div>
              <p className="mb-2 text-xs text-slate-600">
                {chartMetric.description} The chart is specific to this metric and does not rank models universally.
              </p>
              <div className="h-80 overflow-x-auto">
                <div className="h-full min-w-[520px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={chartData} margin={{ bottom: 24 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" tick={{ fontSize: 10 }} interval={0} angle={-10} textAnchor="end" />
                      <YAxis
                        domain={activeTaskType === "classification" ? [0, 1] : ["auto", "auto"]}
                        tick={{ fontSize: 11 }}
                        label={{
                          value:
                            activeTaskType === "regression" &&
                            (chartMetric.key === "mae" || chartMetric.key === "rmse")
                              ? "Target units"
                              : chartMetric.label,
                          angle: -90,
                          position: "insideLeft",
                          style: { fontSize: 10 },
                        }}
                      />
                      <Tooltip />
                      <Legend />
                      {hasTrtrChartValues && (
                        <Bar dataKey="trtr" name="TRTR · real-data baseline" fill="#334155" radius={[5, 5, 0, 0]} />
                      )}
                      {hasTstrChartValues && (
                        <Bar dataKey="tstr" name="TSTR · synthetic-data training" fill="#0d9488" radius={[5, 5, 0, 0]} />
                      )}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-500">A chart is unavailable because this metric has no numeric values.</p>
          )}
        </section>
      )}

      <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Metric results and interpretation</h2>
          <p className="mt-1 text-xs text-slate-500">
            The gap is TSTR − TRTR. Positive or negative gaps are interpreted using each metric&apos;s direction.
          </p>
        </div>

        {completedGroupEvals.length > 0 && groupCompatibilityIssues.length === 0 && availableMetrics.length > 0 && (
          <section aria-labelledby="utility-interpretation-title" className="rounded-lg bg-teal-50 p-3">
            <h3 id="utility-interpretation-title" className="text-sm font-semibold text-teal-950">
              Research interpretation
            </h3>
            <ul className="mt-2 space-y-1 text-xs text-teal-950">
              {availableMetrics.map((metric) => (
                <li key={metric.key}>{summarizeUtilityMetric(completedGroupEvals, metric)}</li>
              ))}
            </ul>
            <p className="mt-2 text-xs text-teal-900">
              Each TSTR−TRTR gap is shown on its metric&apos;s own scale; no universal “close” threshold or combined
              utility score is applied. These are descriptive results, not a significance test.
            </p>
          </section>
        )}

        {groupCompatibilityIssues.length > 0 && completedGroupEvals.length > 0 && (
          <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            Group-wide interpretation is unavailable because these saved records have inconsistent comparison settings.
            Review each paired TRTR/TSTR result separately.
          </p>
        )}

        {completedGroupEvals.length > 0 && (
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full min-w-[900px] text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2.5">Generation experiment</th>
                  <th className="px-3 py-2.5">Metric (direction)</th>
                  <th className="px-3 py-2.5">TRTR mean (SD)</th>
                  <th className="px-3 py-2.5">TSTR mean (SD)</th>
                  <th className="px-3 py-2.5">TSTR − TRTR</th>
                  <th className="px-3 py-2.5">Interpretation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {completedGroupEvals.flatMap((evaluation) => {
                  const metrics =
                    groupCompatibilityIssues.length === 0
                      ? availableMetrics
                      : getUtilityMetrics(evaluation.task_type).filter((metric) =>
                          numericMetric(evaluation.trtr_metrics?.[metric.key]) !== null ||
                          numericMetric(evaluation.tstr_metrics?.[metric.key]) !== null
                        );

                  return metrics.map((metric) => {
                    const comparison = compareUtilityMetric(evaluation, metric);
                    return (
                      <tr key={`${evaluation.id}-${metric.key}`} className="align-top">
                        <th className="px-3 py-2.5 font-medium text-slate-800">
                          {evaluation.model_name} ({evaluation.generation_job.slice(0, 6)})
                        </th>
                        <td className="px-3 py-2.5 text-slate-700">
                          {metric.label}
                          <span className="mt-0.5 block text-[11px] text-slate-500">
                            {metric.direction === "higher" ? "Higher is better" : "Lower is better"}
                          </span>
                        </td>
                        <td className="px-3 py-2.5 tabular-nums text-slate-700">
                          {metric.key === "r2" ? "R²" : `${metric.label}`}=
                          {formatWithStd(
                            evaluation.trtr_metrics?.[metric.key],
                            evaluation.trtr_metrics?.[`${metric.key}_std`]
                          )}
                        </td>
                        <td className="px-3 py-2.5 tabular-nums text-slate-700">
                          {metric.key === "r2" ? "R²" : `${metric.label}`}=
                          {formatWithStd(
                            evaluation.tstr_metrics?.[metric.key],
                            evaluation.tstr_metrics?.[`${metric.key}_std`]
                          )}
                        </td>
                        <td className="px-3 py-2.5 tabular-nums text-slate-700">
                          {formatMetricDifference(comparison.difference)}
                        </td>
                        <td className="max-w-sm px-3 py-2.5 text-slate-600">
                          {describeUtilityMetric(evaluation, metric)}
                        </td>
                      </tr>
                    );
                  });
                })}
                {completedGroupEvals.every((evaluation) =>
                  (groupCompatibilityIssues.length === 0
                    ? availableMetrics
                    : getUtilityMetrics(evaluation.task_type).filter((metric) =>
                        numericMetric(evaluation.trtr_metrics?.[metric.key]) !== null ||
                        numericMetric(evaluation.tstr_metrics?.[metric.key]) !== null
                      )
                  ).length === 0
                ) && (
                  <tr>
                    <td colSpan={6} className="px-4 py-5 text-slate-500">
                      No numeric metrics were returned. TRTR and TSTR metrics are unavailable (N/A).
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}

        {evalsLoading && groupEvals.length === 0 ? (
          <p className="text-sm text-slate-500">Loading ML utility evaluations…</p>
        ) : evalsError && groupEvals.length === 0 ? (
          <p role="alert" className="text-sm text-rose-700">Evaluation results are unavailable.</p>
        ) : groupEvals.length === 0 ? (
          <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-600">
            No evaluation exists for this dataset yet. Select a target and run an ML utility evaluation above.
          </p>
        ) : completedGroupEvals.length === 0 ? (
          <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-600">
            No completed results are available in this group yet. Pending, running, and failed evaluations are not
            treated as completed metric results.
          </p>
        ) : null}
      </section>

      <section className="rounded-xl border border-slate-200 bg-slate-100 p-4 text-xs text-slate-700">
        <div className="flex items-start gap-2.5">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
          <div>
            <h2 className="font-semibold text-slate-900">How to read repeated results</h2>
            <p className="mt-1">
              TRTR (Train on Real, Test on Real) is the real-data baseline. TSTR (Train on Synthetic, Test on Real)
              measures predictive performance when training on synthetic data. Reported means and standard deviations
              are read from persisted repeated-seed results; standard deviation describes observed variability across
              repetitions, not a confidence interval or significance test.
            </p>
          </div>
        </div>
        <details className="mt-3">
          <summary className="cursor-pointer font-semibold text-slate-800">Evaluation limitations</summary>
          <ul className="mt-2 list-inside list-disc space-y-1">
            <li>Utility depends on the selected dataset, target, algorithm, split, and preprocessing.</li>
            <li>Results can vary by random seed; incomplete repetitions limit the evidence available.</li>
            <li>Good predictive performance does not prove privacy protection.</li>
            <li>Performance for one target and task does not establish usefulness for other tasks.</li>
            <li>TSTR and TRTR rely on this evaluation&apos;s shared real-data split methodology.</li>
            <li>No statistical significance test is applied to these persisted summaries.</li>
          </ul>
        </details>
      </section>
    </div>
  );
}
