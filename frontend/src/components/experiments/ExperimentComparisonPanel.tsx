import { useMemo } from "react";
import { AlertTriangle, Info, X } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { GenerationJob, MLUtilityEvaluation } from "../../types";
import {
  assessExperimentCompatibility,
  assessUtilityGroupCompatibility,
  FIDELITY_DISTANCE_METRICS,
  FIDELITY_QUALITY_METRICS,
  getUtilityMetrics,
  numericMetric,
  PRIVACY_METRICS,
  rankMetricValues,
  type ComparisonMetric,
} from "../../utils/experimentComparison";

interface ExperimentComparisonPanelProps {
  experiments: GenerationJob[];
  utilityEvaluations: MLUtilityEvaluation[];
  utilityLoading: boolean;
  utilityError: unknown;
  onRemoveExperiment: (id: string) => void;
}

const CHART_COLORS = ["#0d9488", "#2563eb", "#7c3aed", "#ea580c", "#475569", "#db2777"];

function experimentLabel(job: GenerationJob): string {
  return `${job.model_type_display} (${job.id.slice(0, 8)})`;
}

function formatMetric(value: unknown): string {
  const numeric = numericMetric(value);
  return numeric === null ? "N/A" : numeric.toFixed(4);
}

function formatMeanStd(mean: unknown, std: unknown): string {
  const meanValue = numericMetric(mean);
  if (meanValue === null) return "N/A";
  const stdValue = numericMetric(std);
  return stdValue === null
    ? meanValue.toFixed(4)
    : `${meanValue.toFixed(4)} ± ${stdValue.toFixed(4)}`;
}

function configuredColumns(value: unknown): string {
  if (!Array.isArray(value)) return "Not recorded";
  const names = value.filter((item): item is string => typeof item === "string");
  return names.length ? names.join(", ") : "None configured";
}

function getNestedMetric(
  job: GenerationJob,
  category: "fidelity" | "privacy",
  key: string
): number | null {
  const values = job.evaluation_json?.[category];
  return values && typeof values === "object"
    ? numericMetric(values[key])
    : null;
}

function summarizeMetric(
  jobs: GenerationJob[],
  metric: ComparisonMetric,
  category: "fidelity" | "privacy"
): string {
  const values = jobs.map((job) => ({
    id: job.id,
    value: getNestedMetric(job, category, metric.key),
  }));
  const ranking = rankMetricValues(values, metric.direction);
  if (ranking.available === 0) return `${metric.label}: no values available.`;
  if (ranking.available === 1) {
    const only = jobs.find((job) => job.id === values.find((entry) => entry.value !== null)?.id);
    return `${metric.label}: available only for ${only ? experimentLabel(only) : "one experiment"}.`;
  }
  const leaders = jobs
    .filter((job) => ranking.bestIds.includes(job.id))
    .map(experimentLabel)
    .join(", ");
  return `${metric.label}: ${ranking.tied ? "Tie" : "Best available"} — ${leaders}.`;
}

function MetricsChart({
  jobs,
  metrics,
  category,
  title,
  fixedUnitScale = false,
}: {
  jobs: GenerationJob[];
  metrics: ComparisonMetric[];
  category: "fidelity" | "privacy";
  title: string;
  fixedUnitScale?: boolean;
}) {
  const data = metrics.map((metric) => {
    const row: Record<string, string | number | null> = { metric: metric.label };
    jobs.forEach((job, index) => {
      row[`experiment${index}`] = getNestedMetric(job, category, metric.key);
    });
    return row;
  });
  const hasValues = data.some((row) =>
    jobs.some((_, index) => typeof row[`experiment${index}`] === "number")
  );
  if (!hasValues) return null;

  return (
    <section className="rounded-lg border border-slate-200 p-4">
      <h4 className="mb-3 text-sm font-semibold text-slate-800">{title}</h4>
      <div className="h-64 overflow-x-auto">
        <div className="h-full min-w-[440px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data} margin={{ bottom: 24 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="metric" tick={{ fontSize: 10 }} interval={0} angle={-12} textAnchor="end" />
              <YAxis
                domain={fixedUnitScale ? [0, 1] : ["auto", "auto"]}
                tick={{ fontSize: 11 }}
              />
              <Tooltip />
              <Legend />
              {jobs.map((job, index) => (
                <Bar
                  key={job.id}
                  dataKey={`experiment${index}`}
                  name={experimentLabel(job)}
                  fill={CHART_COLORS[index % CHART_COLORS.length]}
                  maxBarSize={34}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}

function MetricTable({
  jobs,
  metrics,
  category,
}: {
  jobs: GenerationJob[];
  metrics: ComparisonMetric[];
  category: "fidelity" | "privacy";
}) {
  return (
    <div className="overflow-x-auto rounded-lg border border-slate-200">
      <table className="w-full min-w-[640px] text-left text-xs">
        <thead className="bg-slate-50 text-slate-600">
          <tr>
            <th className="px-3 py-2.5">Metric</th>
            <th className="px-3 py-2.5">Better direction</th>
            {jobs.map((job) => (
              <th key={job.id} className="px-3 py-2.5">
                {experimentLabel(job)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {metrics.map((metric) => (
            <tr key={metric.key}>
              <th className="px-3 py-2.5 font-medium text-slate-800">{metric.label}</th>
              <td className="px-3 py-2.5 text-slate-500">
                {metric.direction === "higher" ? "Higher" : "Lower"}
              </td>
              {jobs.map((job) => (
                <td key={job.id} className="px-3 py-2.5 tabular-nums text-slate-700">
                  {formatMetric(getNestedMetric(job, category, metric.key))}
                </td>
              ))}
            </tr>
          ))}
          {category === "privacy" && (
            <tr>
              <th className="px-3 py-2.5 font-medium text-slate-800">Privacy risk label</th>
              <td className="px-3 py-2.5 text-slate-500">Categorical</td>
              {jobs.map((job) => (
                <td key={job.id} className="px-3 py-2.5 text-slate-700">
                  {typeof job.evaluation_json?.privacy?.privacy_risk_label === "string"
                    ? job.evaluation_json.privacy.privacy_risk_label
                    : "N/A"}
                </td>
              ))}
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}

function ModelUtilityComparison({
  evaluations,
  utilityLoading,
  utilityError,
  jobs,
}: {
  evaluations: MLUtilityEvaluation[];
  utilityLoading: boolean;
  utilityError: unknown;
  jobs: GenerationJob[];
}) {
  const selectedIds = useMemo(() => new Set(jobs.map((job) => job.id)), [jobs]);
  const groupMap = new Map<string, MLUtilityEvaluation[]>();
  const selectedResults = evaluations.filter(
    (evaluation) =>
      selectedIds.has(evaluation.generation_job) && evaluation.status === "completed"
  );
  selectedResults.forEach((evaluation) => {
    const group = groupMap.get(evaluation.experiment_group) ?? [];
    group.push(evaluation);
    groupMap.set(evaluation.experiment_group, group);
  });
  const groups = Array.from(groupMap.entries());
  const unfinishedCount = evaluations.filter(
    (evaluation) =>
      selectedIds.has(evaluation.generation_job) &&
      (evaluation.status === "pending" || evaluation.status === "running")
  ).length;

  return (
    <section aria-labelledby="comparison-ml-title" className="space-y-3">
      <div>
        <h3 id="comparison-ml-title" className="text-sm font-semibold text-slate-900">
          Downstream ML utility (TRTR vs TSTR)
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Utility results are compared only inside their saved experiment group, which records a shared target,
          task, algorithm, dataset context, preprocessing, and seed set.
        </p>
      </div>

      {utilityLoading ? (
        <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
          Loading persisted ML utility results…
        </p>
      ) : utilityError ? (
        <p role="alert" className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          ML utility results could not be loaded:{" "}
          {utilityError instanceof Error ? utilityError.message : "Unknown error"}
        </p>
      ) : groups.length === 0 ? (
        <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
          No completed ML utility results exist for these experiments yet. Run an evaluation in Downstream ML Utility
          to compare TRTR baselines and TSTR results.
          {unfinishedCount > 0 && ` ${unfinishedCount} result${unfinishedCount === 1 ? " is" : "s are"} still pending.`}
        </p>
      ) : (
        <div className="space-y-4">
          {groups.map(([groupId, groupEvaluations]) => {
            const compatibility = assessUtilityGroupCompatibility(groupEvaluations);
            const compatible = compatibility.length === 0;
            const taskType = groupEvaluations[0].task_type;
            const metrics = getUtilityMetrics(taskType);
            const tstrRanking = metrics.map((metric) => {
              const ranking = rankMetricValues(
                groupEvaluations.map((evaluation) => ({
                  id: evaluation.generation_job,
                  value: numericMetric(evaluation.tstr_metrics[metric.key]),
                })),
                metric.direction
              );
              const best = groupEvaluations
                .filter((evaluation) => ranking.bestIds.includes(evaluation.generation_job))
                .map((evaluation) => `${evaluation.model_name} (${evaluation.generation_job.slice(0, 8)})`)
                .join(", ");
              return ranking.available > 1
                ? `${metric.label}: ${ranking.tied ? "tie" : "best TSTR"} — ${best}.`
                : `${metric.label}: insufficient comparable values.`;
            });

            return (
              <article key={groupId} className="space-y-3 rounded-lg border border-slate-200 p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h4 className="text-sm font-semibold text-slate-800">
                      Saved utility group · {groupEvaluations[0].target_column} ({taskType})
                    </h4>
                    <p className="mt-0.5 text-xs text-slate-500">
                      {groupEvaluations[0].algorithm} · dataset v{groupEvaluations[0].dataset_version} · group{" "}
                      {groupId.slice(0, 8)}
                    </p>
                  </div>
                  <span
                    className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                      compatible
                        ? "bg-emerald-50 text-emerald-800"
                        : "bg-amber-50 text-amber-800"
                    }`}
                  >
                    {compatible ? "Comparable utility results" : "Not directly comparable"}
                  </span>
                </div>

                {!compatible && (
                  <ul className="list-inside list-disc rounded-md bg-amber-50 p-2 text-xs text-amber-900">
                    {compatibility.map((reason) => <li key={reason}>{reason}</li>)}
                  </ul>
                )}
                {compatible && groupEvaluations.length > 1 && (
                  <ul className="space-y-1 text-xs text-slate-700">
                    {tstrRanking.map((summary) => <li key={summary}>{summary}</li>)}
                  </ul>
                )}
                {groupEvaluations.length < 2 && (
                  <p className="text-xs text-slate-600">
                    Only one selected experiment has a completed result in this group; cross-experiment utility
                    comparison is unavailable.
                  </p>
                )}

                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full min-w-[680px] text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2.5">Experiment</th>
                        <th className="px-3 py-2.5">TRTR baseline</th>
                        <th className="px-3 py-2.5">TSTR on real test split</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {groupEvaluations.map((evaluation) => (
                        <tr key={evaluation.id}>
                          <th className="px-3 py-2.5 font-medium text-slate-800">
                            {evaluation.model_name} ({evaluation.generation_job.slice(0, 8)})
                          </th>
                          {[evaluation.trtr_metrics, evaluation.tstr_metrics].map((record, index) => (
                            <td key={index} className="px-3 py-2.5 text-slate-700">
                              {metrics.map((metric) => (
                                <span key={metric.key} className="mr-3 inline-block whitespace-nowrap">
                                  {metric.label}:{" "}
                                  {formatMeanStd(
                                    record[metric.key],
                                    record[`${metric.key}_std`]
                                  )}
                                </span>
                              ))}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}

export function ExperimentComparisonPanel({
  experiments,
  utilityEvaluations,
  utilityLoading,
  utilityError,
  onRemoveExperiment,
}: ExperimentComparisonPanelProps) {
  const compatibility = assessExperimentCompatibility(experiments);
  const qualityMetrics = FIDELITY_QUALITY_METRICS;
  const distanceMetrics = FIDELITY_DISTANCE_METRICS;

  return (
    <div className="space-y-6">
      <section aria-labelledby="comparison-selection-title" className="space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 id="comparison-selection-title" className="text-base font-semibold text-slate-900">
              Detailed Experiment Comparison
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Metric leaders are reported individually. Metrics are not combined into a universal score or winner.
            </p>
          </div>
          {experiments.length > 0 && (
            <span className="text-xs font-medium text-slate-500">
              {experiments.length} completed experiments selected
            </span>
          )}
        </div>

        {experiments.length < 2 ? (
          <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
            <p>
              {experiments.length === 0
                ? "Select at least two completed experiments above to start a detailed comparison."
                : "Select one more completed experiment above to compare results."}
              {" "}Pending, failed, and cancelled jobs are not treated as completed evaluation results.
            </p>
          </div>
        ) : (
          <ul className="flex flex-wrap gap-2">
            {experiments.map((job) => (
              <li
                key={job.id}
                className="inline-flex items-center gap-2 rounded-full border border-teal-200 bg-teal-50 py-1 pl-3 pr-1 text-xs font-medium text-teal-900"
              >
                {experimentLabel(job)}
                <button
                  type="button"
                  aria-label={`Remove ${experimentLabel(job)} from comparison`}
                  onClick={() => onRemoveExperiment(job.id)}
                  className="rounded-full p-1 hover:bg-teal-100 focus:outline-none focus:ring-2 focus:ring-teal-600"
                >
                  <X className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      {experiments.length >= 2 && (
        <>
          <section aria-labelledby="comparison-summary-title" className="space-y-3">
            <h3 id="comparison-summary-title" className="text-sm font-semibold text-slate-900">
              Comparison summary
            </h3>
            <div
              role="status"
              className={`flex items-start gap-2 rounded-lg border p-3 text-xs ${
                compatibility.directlyComparable
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                  : "border-amber-200 bg-amber-50 text-amber-900"
              }`}
            >
              {compatibility.directlyComparable ? (
                <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              ) : (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              )}
              <div>
                <strong>
                  {compatibility.directlyComparable
                    ? "Same dataset, row counts, preprocessing, and privacy basis."
                    : compatibility.comparable
                      ? "Same data basis, but other run settings differ; this is not a fully controlled comparison."
                      : "These experiments are not directly comparable as a controlled comparison."}
                </strong>
                {!compatibility.comparable && (
                  <ul className="mt-1 list-inside list-disc">
                    {compatibility.differences.map((difference) => (
                      <li key={difference}>{difference}</li>
                    ))}
                  </ul>
                )}
                {compatibility.settingDifferences.length > 0 && (
                  <ul className="mt-1 list-inside list-disc">
                    <li>Other settings differ: {compatibility.settingDifferences.join("; ")}.</li>
                  </ul>
                )}
                <p className="mt-1">
                  Results below are descriptive per-metric comparisons; they do not establish an overall winner.
                </p>
              </div>
            </div>

            <div className="grid gap-3 lg:grid-cols-3">
              <div className="rounded-lg border border-slate-200 p-3">
                <h4 className="mb-2 text-xs font-semibold text-slate-800">Fidelity</h4>
                <ul className="space-y-1 text-xs text-slate-600">
                  {[...qualityMetrics, ...distanceMetrics].map((metric) => (
                    <li key={metric.key}>{summarizeMetric(experiments, metric, "fidelity")}</li>
                  ))}
                </ul>
              </div>
              <div className="rounded-lg border border-slate-200 p-3">
                <h4 className="mb-2 text-xs font-semibold text-slate-800">Privacy indicators</h4>
                <ul className="space-y-1 text-xs text-slate-600">
                  {PRIVACY_METRICS.map((metric) => (
                    <li key={metric.key}>{summarizeMetric(experiments, metric, "privacy")}</li>
                  ))}
                  <li>
                    Privacy labels:{" "}
                    {experiments.map((job) => {
                      const label = job.evaluation_json?.privacy?.privacy_risk_label;
                      return `${experimentLabel(job)} — ${typeof label === "string" ? label : "N/A"}`;
                    }).join("; ")}
                  </li>
                </ul>
              </div>
              <div className="rounded-lg border border-slate-200 p-3">
                <h4 className="mb-2 text-xs font-semibold text-slate-800">Downstream ML utility</h4>
                <p className="text-xs text-slate-600">
                  TSTR leaders are calculated only within compatible saved utility groups. Different targets,
                  tasks, algorithms, dataset versions, preprocessing, or seed sets are kept separate.
                </p>
              </div>
            </div>
          </section>

          <section aria-labelledby="comparison-fidelity-title" className="space-y-3">
            <div>
              <h3 id="comparison-fidelity-title" className="text-sm font-semibold text-slate-900">
                Fidelity comparison
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                Quality scores are higher-is-better; Wasserstein distance and correlation MAE are lower-is-better.
                Unavailable values remain N/A.
              </p>
            </div>
            <MetricTable
              jobs={experiments}
              metrics={[...qualityMetrics, ...distanceMetrics]}
              category="fidelity"
            />
            <div className="grid gap-3 xl:grid-cols-2">
              <MetricsChart
                jobs={experiments}
                metrics={qualityMetrics}
                category="fidelity"
                title="Quality metrics (0–1, higher is better)"
                fixedUnitScale
              />
              <MetricsChart
                jobs={experiments}
                metrics={distanceMetrics}
                category="fidelity"
                title="Distribution and correlation error (lower is better)"
              />
            </div>
          </section>

          <section aria-labelledby="comparison-privacy-title" className="space-y-3">
            <div>
              <h3 id="comparison-privacy-title" className="text-sm font-semibold text-slate-900">
                Privacy comparison
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                These are empirical privacy-risk indicators, not formal differential privacy guarantees.
                Higher protection scores and lower duplicate or membership-inference rates are preferable.
                Membership-inference risk is the measured attack advantage; zero is the random-guessing baseline.
              </p>
            </div>
            <MetricTable jobs={experiments} metrics={PRIVACY_METRICS} category="privacy" />
            <MetricsChart
              jobs={experiments}
              metrics={PRIVACY_METRICS}
              category="privacy"
              title="Available empirical privacy indicators (0–1)"
              fixedUnitScale
            />
            <div className="grid gap-3 md:grid-cols-2">
              {experiments.map((job) => {
                const config = job.privacy_config_snapshot;
                const privacy = job.evaluation_json?.privacy;
                const disclosureColumns = privacy?.disclosure_protection_columns;
                return (
                  <article key={job.id} className="rounded-lg border border-slate-200 p-3 text-xs">
                    <h4 className="font-semibold text-slate-800">{experimentLabel(job)}</h4>
                    <p className="mt-1 text-slate-600">
                      Configured quasi-identifiers: {configuredColumns(config?.quasi_identifier_columns)}
                    </p>
                    <p className="text-slate-600">
                      Configured sensitive attributes: {configuredColumns(config?.sensitive_attribute_columns)}
                    </p>
                    <p className="mt-1 text-slate-600">
                      Used for disclosure evaluation:{" "}
                      {privacy
                        ? `quasi-identifiers: ${configuredColumns(
                            privacy.quasi_identifiers_used ?? disclosureColumns?.quasi_identifiers
                          )}; sensitive attributes: ${configuredColumns(
                            privacy.sensitive_columns_used ?? disclosureColumns?.sensitive_attributes
                          )}`
                        : "N/A"}
                    </p>
                    {typeof privacy?.disclosure_note === "string" && (
                      <p className="mt-1 text-slate-500">{privacy.disclosure_note}</p>
                    )}
                  </article>
                );
              })}
            </div>
          </section>

          <section aria-labelledby="comparison-generation-title" className="space-y-3">
            <div>
              <h3 id="comparison-generation-title" className="text-sm font-semibold text-slate-900">
                Generation performance and configuration
              </h3>
              <p className="mt-1 text-xs text-slate-500">
                Training duration and settings are shown as recorded for each completed generation job.
              </p>
            </div>
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full min-w-[900px] text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-3 py-2.5">Experiment / model</th>
                    <th className="px-3 py-2.5">Dataset version / fingerprint</th>
                    <th className="px-3 py-2.5">Training → generated rows</th>
                    <th className="px-3 py-2.5">Duration</th>
                    <th className="px-3 py-2.5">Seed / validation</th>
                    <th className="px-3 py-2.5">Generation configuration</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {experiments.map((job) => (
                    <tr key={job.id} className="align-top">
                      <th className="px-3 py-2.5 font-medium text-slate-800">
                        {experimentLabel(job)}
                        <p className="mt-0.5 font-normal text-slate-500">{job.dataset_name}</p>
                      </th>
                      <td className="px-3 py-2.5 text-slate-700">
                        v{job.metadata_version || "N/A"}
                        <p className="mt-0.5 break-all font-mono text-[10px] text-slate-500">
                          {job.dataset_fingerprint || "Fingerprint unavailable"}
                        </p>
                      </td>
                      <td className="px-3 py-2.5 tabular-nums text-slate-700">
                        {job.training_row_count || "N/A"} →{" "}
                        {numericMetric(job.summary_stats?.num_records) === null
                          ? "N/A actual"
                          : `${job.summary_stats.num_records} actual`}{" "}
                        ({job.num_rows} requested)
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        {numericMetric(job.duration_seconds) === null
                          ? "N/A"
                          : `${job.duration_seconds?.toFixed(2)} s`}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        Seed {job.random_seed}
                        <p className={job.validation_passed ? "text-emerald-700" : "text-amber-700"}>
                          {job.validation_passed ? "Validation passed" : "Validation issues"}
                        </p>
                        {job.validation_errors.length > 0 && (
                          <p className="mt-1 max-w-xs text-slate-500">
                            {job.validation_errors.join("; ")}
                          </p>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700">
                        <div>Epochs: {job.epochs || "N/A"} · Batch: {job.batch_size || "N/A"}</div>
                        <pre className="mt-1 max-w-xs overflow-x-auto whitespace-pre-wrap break-all rounded bg-slate-50 p-2 text-[10px]">
                          {JSON.stringify(job.model_config ?? {}, null, 2)}
                        </pre>
                        <details className="mt-1">
                          <summary className="cursor-pointer text-teal-700">Run snapshots</summary>
                          <pre className="mt-1 max-w-xs overflow-x-auto whitespace-pre-wrap break-all rounded bg-slate-50 p-2 text-[10px]">
                            {JSON.stringify(
                              {
                                preprocessing_config: job.preprocessing_config_snapshot ?? null,
                                applied_preprocessing: job.preprocessing_decisions ?? null,
                                privacy_config: job.privacy_config_snapshot ?? null,
                                column_overrides: job.column_overrides_snapshot ?? null,
                              },
                              null,
                              2
                            )}
                          </pre>
                        </details>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <ModelUtilityComparison
            evaluations={utilityEvaluations}
            utilityLoading={utilityLoading}
            utilityError={utilityError}
            jobs={experiments}
          />
        </>
      )}
    </div>
  );
}
