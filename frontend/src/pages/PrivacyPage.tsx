import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ShieldAlert } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { listDatasets, listJobs } from "../api";

export function PrivacyPage({ token }: { token: string }) {
  const [selectedDataset, setSelectedDataset] = useState<string>("all");
  const { data: datasets = [] } = useQuery({ queryKey: ["datasets", ""], queryFn: () => listDatasets(token) });
  const { data: jobs = [], isLoading } = useQuery({ queryKey: ["jobs"], queryFn: () => listJobs(token) });

  const completedJobs = jobs.filter((j) => {
    if (j.status !== "completed" || !j.evaluation_json?.privacy) return false;
    if (selectedDataset === "all") return true;
    if (selectedDataset === "builtin") return j.dataset === null;
    return j.dataset === selectedDataset;
  });

  const chartData = completedJobs.map((j) => ({
    label: `${j.model_type_display} (${j.id.slice(0, 6)})`,
    new_row_synthesis: Number(j.evaluation_json.privacy?.new_row_synthesis ?? 0),
    dcr_baseline_protection: Number(j.evaluation_json.privacy?.dcr_baseline_protection ?? 0),
    disclosure_protection: Number(j.evaluation_json.privacy?.disclosure_protection ?? 0),
  }));

  function riskBadge(label: string) {
    if (label.includes("Low")) return "bg-emerald-50 text-emerald-700";
    if (label.includes("Moderate")) return "bg-amber-50 text-amber-700";
    return "bg-rose-50 text-rose-700";
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Privacy Risk Analysis</h1>
          <p className="text-sm text-slate-500">
            Experiment-specific disclosure, nearest-neighbour distance (DCR), and duplicate indicators.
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

      <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong>Methodological Limitation:</strong> Higher <code>NewRowSynthesis</code>,{" "}
          <code>DCRBaselineProtection</code>, and <code>DisclosureProtection</code> indicate lower observed empirical
          risk; lower duplicate rates are better. These indicators are <strong>not</strong> formal Differential Privacy
          guarantees.
        </div>
      </div>

      {chartData.length > 0 && (
        <section className="bg-white rounded-xl border border-slate-200 p-5">
          <h2 className="text-base font-semibold text-slate-900 mb-4">Privacy Protection Indicators</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="new_row_synthesis" name="New Row Synthesis" fill="#0d9488" radius={[6, 6, 0, 0]} />
                <Bar dataKey="dcr_baseline_protection" name="DCR Protection" fill="#0f172a" radius={[6, 6, 0, 0]} />
                <Bar dataKey="disclosure_protection" name="Disclosure Protection" fill="#0284c7" radius={[6, 6, 0, 0]} />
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
                <th className="px-4 py-3">Risk Band</th>
                <th className="px-4 py-3">New Row Synth</th>
                <th className="px-4 py-3">DCR Prot.</th>
                <th className="px-4 py-3">Disclosure Prot.</th>
                <th className="px-4 py-3">DCR Mean / Min</th>
                <th className="px-4 py-3">Near-Dup Rate</th>
                <th className="px-4 py-3">MIA AUC / Adv.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {isLoading ? (
                <tr>
                  <td colSpan={9} className="px-4 py-6 text-slate-500">
                    Loading privacy metrics...
                  </td>
                </tr>
              ) : completedJobs.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-6 text-slate-500">
                    No completed experiments for this dataset selection.
                  </td>
                </tr>
              ) : (
                completedJobs.map((j) => {
                  const p = j.evaluation_json.privacy ?? {};
                  const label = String(p.privacy_risk_label ?? "Moderate observed risk (empirical)");
                  return (
                    <tr key={j.id}>
                      <td className="px-4 py-3 font-semibold text-slate-900">
                        {j.model_type_display} <span className="text-slate-400">({j.id.slice(0, 6)})</span>
                      </td>
                      <td className="px-4 py-3 text-slate-600">{j.dataset_name}</td>
                      <td className="px-4 py-3">
                        <span className={`px-2 py-0.5 rounded-full font-medium ${riskBadge(label)}`}>{label}</span>
                      </td>
                      <td className="px-4 py-3">{p.new_row_synthesis ?? "—"}</td>
                      <td className="px-4 py-3">{p.dcr_baseline_protection ?? "—"}</td>
                      <td className="px-4 py-3">{p.disclosure_protection ?? "—"}</td>
                      <td className="px-4 py-3">
                        {p.dcr_mean ?? "—"} / {p.dcr_min ?? "—"}
                      </td>
                      <td className="px-4 py-3">{p.near_duplicate_rate ?? "—"}</td>
                      <td className="px-4 py-3">
                        {p.mia_roc_auc ?? "—"} / {p.mia_attack_advantage ?? "—"}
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
