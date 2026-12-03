import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Info } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { listDatasets, listJobs } from "../api";

function toNumericOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function formatMetric(val: unknown, digits = 4): string {
  const num = toNumericOrNull(val);
  return num !== null ? num.toFixed(digits) : "Unavailable";
}

export function EvaluationPage({ token }: { token: string }) {
  const [selectedDataset, setSelectedDataset] = useState<string>("all");
  const { data: datasets = [] } = useQuery({ queryKey: ["datasets", ""], queryFn: () => listDatasets(token) });
  const { data: jobs = [], isLoading } = useQuery({ queryKey: ["jobs"], queryFn: () => listJobs(token) });

  const completedJobs = jobs.filter((j) => {
    if (j.status !== "completed" || !j.evaluation_json?.fidelity) return false;
    if (selectedDataset === "all") return true;
    if (selectedDataset === "builtin") return j.dataset === null;
    return j.dataset === selectedDataset;
  });

  // Preserve null for unavailable metrics so missing values are excluded rather than plotted as 0
  const chartData = completedJobs.map((j) => {
    const f = j.evaluation_json.fidelity ?? {};
    return {
      label: `${j.model_type_display} (${j.id.slice(0, 6)})`,
      quality_overall: toNumericOrNull(f.quality_overall),
      column_shapes: toNumericOrNull(f.column_shapes),
      column_pair_trends: toNumericOrNull(f.column_pair_trends),
    };
  });

  const hasQuality = chartData.some((d) => d.quality_overall !== null);
  const hasShapes = chartData.some((d) => d.column_shapes !== null);
  const hasPairs = chartData.some((d) => d.column_pair_trends !== null);
  const hasAnyChartMetric = hasQuality || hasShapes || hasPairs;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Statistical Fidelity Evaluation</h1>
          <p className="text-sm text-slate-500">
            Experiment-scoped SDMetrics fidelity, Wasserstein distance, correlation MAE, and missingness results.
          </p>
        </div>
        <select
          value={selectedDataset}
          onChange={(e) => setSelectedDataset(e.target.value)}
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
      </div>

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
                <th className="px-4 py-3">Dataset (Rows)</th>
                <th className="px-4 py-3">Overall Quality</th>
                <th className="px-4 py-3">Column Shapes</th>
                <th className="px-4 py-3">Pair Trends</th>
                <th className="px-4 py-3">Data Validity</th>
                <th className="px-4 py-3">Wasserstein</th>
                <th className="px-4 py-3">Corr. MAE</th>
                <th className="px-4 py-3">Rare Cat.</th>
                <th className="px-4 py-3">Missing Sim.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {isLoading ? (
                <tr>
                  <td colSpan={10} className="px-4 py-6 text-slate-500">
                    Loading experiment evaluations...
                  </td>
                </tr>
              ) : completedJobs.length === 0 ? (
                <tr>
                  <td colSpan={10} className="px-4 py-6 text-slate-500">
                    No completed experiments found for this dataset selection. Run an experiment in Generate Synthetic.
                  </td>
                </tr>
              ) : (
                completedJobs.map((j) => {
                  const f = j.evaluation_json.fidelity ?? {};
                  return (
                    <tr key={j.id}>
                      <td className="px-4 py-3 font-semibold text-slate-900">
                        {j.model_type_display} <span className="text-slate-400">({j.id.slice(0, 6)})</span>
                      </td>
                      <td className="px-4 py-3 text-slate-600">
                        {j.dataset_name} ({j.training_row_count} → {j.num_rows})
                      </td>
                      <td className="px-4 py-3">{formatMetric(f.quality_overall)}</td>
                      <td className="px-4 py-3">{formatMetric(f.column_shapes)}</td>
                      <td className="px-4 py-3">{formatMetric(f.column_pair_trends)}</td>
                      <td className="px-4 py-3">{formatMetric(f.data_validity)}</td>
                      <td className="px-4 py-3">{formatMetric(f.wasserstein_mean)}</td>
                      <td className="px-4 py-3">{formatMetric(f.correlation_mae)}</td>
                      <td className="px-4 py-3">{formatMetric(f.rare_category_preservation)}</td>
                      <td className="px-4 py-3">{formatMetric(f.missing_value_similarity)}</td>
                    </tr>
                  );
                })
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
          correlation drift (lower is better; marked <em>Unavailable</em> if fewer than 2 numerical columns exist).
        </div>
      </section>
    </div>
  );
}
