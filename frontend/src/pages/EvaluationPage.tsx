import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { listDatasets, listJobs } from "../api";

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

  const chartData = completedJobs.map((j) => ({
    label: `${j.model_type_display} (${j.id.slice(0, 6)})`,
    quality_overall: j.evaluation_json.fidelity?.quality_overall ?? 0,
    column_shapes: j.evaluation_json.fidelity?.column_shapes ?? 0,
    column_pair_trends: j.evaluation_json.fidelity?.column_pair_trends ?? 0,
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Statistical Fidelity Evaluation</h1>
          <p className="text-sm text-slate-500">
            Experiment-scoped SDMetrics fidelity and Wasserstein distance results for your selected dataset.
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

      {chartData.length > 0 && (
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
                <Bar dataKey="quality_overall" name="Overall Quality" fill="#0d9488" radius={[6, 6, 0, 0]} />
                <Bar dataKey="column_shapes" name="Column Shapes" fill="#0f172a" radius={[6, 6, 0, 0]} />
                <Bar dataKey="column_pair_trends" name="Column Pair Trends" fill="#64748b" radius={[6, 6, 0, 0]} />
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
                <th className="px-4 py-3">Dataset</th>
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
                      <td className="px-4 py-3 text-slate-600">{j.dataset_name}</td>
                      <td className="px-4 py-3">{f.quality_overall?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.column_shapes?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.column_pair_trends?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.data_validity?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.wasserstein_mean?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.correlation_mae?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.rare_category_preservation?.toFixed(4) ?? "—"}</td>
                      <td className="px-4 py-3">{f.missing_value_similarity?.toFixed(4) ?? "—"}</td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
