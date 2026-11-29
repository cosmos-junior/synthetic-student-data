import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { listDatasets, listJobs } from "../api";

export function MlUtilityPage({ token }: { token: string }) {
  const [selectedDataset, setSelectedDataset] = useState<string>("all");
  const { data: datasets = [] } = useQuery({ queryKey: ["datasets", ""], queryFn: () => listDatasets(token) });
  const { data: jobs = [], isLoading } = useQuery({ queryKey: ["jobs"], queryFn: () => listJobs(token) });

  const completedJobs = jobs.filter((j) => {
    if (j.status !== "completed") return false;
    if (selectedDataset === "all") return true;
    if (selectedDataset === "builtin") return j.dataset === null;
    return j.dataset === selectedDataset;
  });

  const jobsWithMl = completedJobs.filter(
    (j) => j.evaluation_json?.ml_utility?.tstr && j.evaluation_json?.ml_utility?.trtr
  );

  const chartData = jobsWithMl.flatMap((j) => {
    const trtr = j.evaluation_json.ml_utility?.trtr ?? {};
    const tstr = j.evaluation_json.ml_utility?.tstr ?? {};
    return [
      {
        label: `TRTR (${j.id.slice(0, 5)})`,
        status_accuracy: trtr.status_accuracy ?? 0,
        status_macro_f1: trtr.status_macro_f1 ?? 0,
        final_score_r2: trtr.final_score_r2 ?? 0,
      },
      {
        label: `${j.model_type_display} TSTR (${j.id.slice(0, 5)})`,
        status_accuracy: tstr.status_accuracy ?? 0,
        status_macro_f1: tstr.status_macro_f1 ?? 0,
        final_score_r2: tstr.final_score_r2 ?? 0,
      },
    ];
  });

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Downstream ML Utility (TRTR vs. TSTR)</h1>
          <p className="text-sm text-slate-500">
            Leak-free evaluation per experiment: synthesizers are trained strictly on the real training split and tested
            on the untouched real holdout partition.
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
              {d.name}
            </option>
          ))}
        </select>
      </div>

      {chartData.length > 0 && (
        <section className="bg-white rounded-xl border border-slate-200 p-5">
          <h2 className="text-base font-semibold text-slate-900 mb-4">TRTR Baseline vs. TSTR Synthetic Models</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis domain={[-0.4, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="status_accuracy" name="Accuracy" fill="#0d9488" radius={[6, 6, 0, 0]} />
                <Bar dataKey="status_macro_f1" name="Macro-F1" fill="#0f172a" radius={[6, 6, 0, 0]} />
                <Bar dataKey="final_score_r2" name="Score R²" fill="#0284c7" radius={[6, 6, 0, 0]} />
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
                <th className="px-4 py-3">TRTR Macro-F1</th>
                <th className="px-4 py-3">TSTR Macro-F1</th>
                <th className="px-4 py-3">TSTR Accuracy</th>
                <th className="px-4 py-3">TSTR R² / RMSE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {isLoading ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-slate-500">
                    Loading ML utility results...
                  </td>
                </tr>
              ) : jobsWithMl.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-slate-500">
                    No ML utility results available for the selected dataset (requires a valid target variable and at
                    least 30 rows). Fidelity and privacy evaluations remain available.
                  </td>
                </tr>
              ) : (
                jobsWithMl.map((j) => {
                  const trtr = j.evaluation_json.ml_utility?.trtr ?? {};
                  const tstr = j.evaluation_json.ml_utility?.tstr ?? {};
                  return (
                    <tr key={j.id}>
                      <td className="px-4 py-3 font-semibold text-slate-900">
                        {j.model_type_display} <span className="text-slate-400">({j.id.slice(0, 6)})</span>
                      </td>
                      <td className="px-4 py-3 text-slate-600">{j.dataset_name}</td>
                      <td className="px-4 py-3">{trtr.status_macro_f1 ?? "—"}</td>
                      <td className="px-4 py-3">{tstr.status_macro_f1 ?? "—"}</td>
                      <td className="px-4 py-3">{tstr.status_accuracy ?? "—"}</td>
                      <td className="px-4 py-3">
                        {tstr.final_score_r2 ?? "—"} / {tstr.final_score_rmse ?? "—"}
                      </td>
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
