import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Info, ShieldAlert, ShieldOff } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { listDatasets, listJobs } from "../api";

function toNumericOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) ? val : null;
}

function formatMetric(val: unknown, digits = 4): string {
  const num = toNumericOrNull(val);
  return num !== null ? num.toFixed(digits) : "N/A";
}

export function PrivacyPage({ token }: { token: string }) {
  const [selectedDataset, setSelectedDataset] = useState<string>("all");
  const { data: datasets = [] } = useQuery({ queryKey: ["datasets", ""], queryFn: () => listDatasets(token) });
  const { data: jobs = [], isLoading } = useQuery({ queryKey: ["jobs"], queryFn: () => listJobs(token) });

  const completedJobs = jobs.filter((j) => {
    if (j.status !== "completed") return false;
    if (!j.evaluation_json?.privacy && !j.evaluation_json?.evaluation_error) return false;
    if (selectedDataset === "all") return true;
    if (selectedDataset === "builtin") return j.dataset === null;
    return j.dataset === selectedDataset;
  });

  // Preserve null for unavailable metrics — never plot as 0
  const chartData = completedJobs.map((j) => {
    const p = j.evaluation_json.privacy ?? {};
    return {
      label: `${j.model_type_display} (${j.id.slice(0, 6)})`,
      new_row_synthesis: toNumericOrNull(p.new_row_synthesis),
      dcr_baseline_protection: toNumericOrNull(p.dcr_baseline_protection),
      disclosure_protection: toNumericOrNull(p.disclosure_protection),
      mia_roc_auc: toNumericOrNull(p.mia_roc_auc),
    };
  });

  const hasNewRow = chartData.some((d) => d.new_row_synthesis !== null);
  const hasDcr = chartData.some((d) => d.dcr_baseline_protection !== null);
  const hasDisclosure = chartData.some((d) => d.disclosure_protection !== null);
  const hasMiaAuc = chartData.some((d) => d.mia_roc_auc !== null);
  const hasAnyChartMetric = hasNewRow || hasDcr || hasDisclosure || hasMiaAuc;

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
            Leak-free empirical disclosure, nearest-neighbour distance (DCR), and split-calibrated MIA evaluation.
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

      {/* Formal DP disclaimer — always visible */}
      <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 flex items-start gap-3 text-xs text-rose-900">
        <ShieldOff className="w-5 h-5 text-rose-600 shrink-0 mt-0.5" />
        <div>
          <strong>Formal Differential Privacy Status: NOT APPLIED.</strong> All metrics on this page are
          empirical proximity indicators only. No formal Differential Privacy mechanism (ε, δ) has been
          implemented. These results do not constitute a mathematical privacy guarantee and do not authorise
          unrestricted data sharing.
        </div>
      </div>

      <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 flex items-start gap-3 text-xs text-amber-900">
        <ShieldAlert className="w-5 h-5 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <strong>Methodological Note:</strong> Privacy metrics are evaluated using a dedicated synthesizer fitted
          strictly on a member training split (never touching holdout non-members). Higher{" "}
          <code>NewRowSynthesis</code>, <code>DCRBaselineProtection</code>, and{" "}
          <code>DisclosureProtection</code> indicate lower observed proximity. For MIA, ROC-AUC near{" "}
          <code>0.50</code> and Attack Advantage near <code>0.00</code> indicate no better than random guessing.{" "}
          <strong>DisclosureProtection</strong> is only computed when quasi-identifiers and sensitive columns are
          configured for the dataset in Dataset Explorer — it displays Unavailable otherwise.
        </div>
      </div>

      {hasAnyChartMetric && (
        <section className="bg-white rounded-xl border border-slate-200 p-5">
          <h2 className="text-base font-semibold text-slate-900 mb-4">Empirical Privacy Indicators</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                {hasNewRow && (
                  <Bar dataKey="new_row_synthesis" name="New Row Synthesis" fill="#0d9488" radius={[6, 6, 0, 0]} />
                )}
                {hasDcr && (
                  <Bar dataKey="dcr_baseline_protection" name="DCR Protection" fill="#0f172a" radius={[6, 6, 0, 0]} />
                )}
                {hasDisclosure && (
                  <Bar
                    dataKey="disclosure_protection"
                    name="Disclosure Protection"
                    fill="#0284c7"
                    radius={[6, 6, 0, 0]}
                  />
                )}
                {hasMiaAuc && (
                  <Bar dataKey="mia_roc_auc" name="MIA ROC-AUC (0.5 = random)" fill="#d97706" radius={[6, 6, 0, 0]} />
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
                <th className="px-4 py-3">Empirical Proximity</th>
                <th className="px-4 py-3">New Row Synth</th>
                <th className="px-4 py-3">DCR Prot.</th>
                <th className="px-4 py-3">Disclosure Prot.</th>
                <th className="px-4 py-3">DCR Mean / Min (Dim)</th>
                <th className="px-4 py-3">Near-Dup</th>
                <th className="px-4 py-3">MIA ROC-AUC / Adv.</th>
                <th className="px-4 py-3">MIA Sample (Cal / Test)</th>
                <th className="px-4 py-3">Formal DP</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {isLoading ? (
                <tr>
                  <td colSpan={10} className="px-4 py-6 text-slate-500">
                    Loading privacy metrics...
                  </td>
                </tr>
              ) : completedJobs.length === 0 ? (
                <tr>
                  <td colSpan={10} className="px-4 py-6 text-slate-500">
                    No completed experiments for this dataset selection.
                  </td>
                </tr>
              ) : (
                completedJobs.map((j) => {
                  const p = j.evaluation_json.privacy ?? {};
                  const label = String(p.privacy_risk_label ?? "Unavailable");
                  const miaStatus = String(p.mia_status ?? "insufficient_sample");
                  const privacyMetrics = p as Record<string, unknown>;
                  const disclosureColumns = privacyMetrics.disclosure_protection_columns as
                    | { quasi_identifiers?: string[]; sensitive_attributes?: string[] }
                    | undefined;
                  const disclosureApplicable =
                    privacyMetrics.disclosure_applicable === true ||
                    (privacyMetrics.disclosure_applicable === undefined && p.disclosure_protection != null);
                  return (
                    <tr key={j.id}>
                      <td className="px-4 py-3 font-semibold text-slate-900">
                        <div>
                          {j.model_type_display} <span className="text-slate-400">({j.id.slice(0, 6)})</span>
                        </div>
                        <div className="text-[11px] font-normal text-slate-500">{j.dataset_name}</div>
                        {j.privacy_eval_version && (
                          <div className="text-[10px] text-slate-400">eval v{j.privacy_eval_version}</div>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        <span className={`px-2 py-0.5 rounded-full font-medium ${riskBadge(label)}`}>{label}</span>
                      </td>
                      <td className="px-4 py-3">{formatMetric(p.new_row_synthesis)}</td>
                      <td className="px-4 py-3">{formatMetric(p.dcr_baseline_protection)}</td>
                      <td className="px-4 py-3">
                        {disclosureApplicable
                          ? formatMetric(p.disclosure_protection)
                          : (
                            <span
                              title={String(p.disclosure_note ?? "Configure quasi-identifiers and sensitive columns in Dataset Explorer.")}
                              className="text-slate-400 cursor-help underline decoration-dotted"
                            >
                              Unavailable
                            </span>
                          )}
                        {disclosureApplicable && disclosureColumns && (
                          <div className="mt-1 max-w-48 text-[10px] text-slate-500">
                            QI: {disclosureColumns.quasi_identifiers?.join(", ") || "—"}; sensitive:{" "}
                            {disclosureColumns.sensitive_attributes?.join(", ") || "—"}
                          </div>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        {formatMetric(p.dcr_mean, 3)} / {formatMetric(p.dcr_min, 3)}{" "}
                        {p.n_encoded_features ? `(${p.n_encoded_features}D)` : ""}
                      </td>
                      <td className="px-4 py-3">{formatMetric(p.near_duplicate_rate)}</td>
                      <td className="px-4 py-3">
                        {miaStatus === "completed"
                          ? `${formatMetric(p.mia_roc_auc)} / ${formatMetric(p.mia_attack_advantage)}`
                          : "Insufficient sample"}
                      </td>
                      <td className="px-4 py-3 text-slate-600">
                        {miaStatus === "completed"
                          ? `${p.mia_calibration_size ?? 0} / ${p.mia_test_size ?? 0} (Prec=${formatMetric(
                              p.mia_precision,
                              2
                            )}, Rec=${formatMetric(p.mia_recall, 2)})`
                          : String(p.mia_note ?? j.evaluation_json?.evaluation_error ?? "Insufficient sample")}
                      </td>
                      <td className="px-4 py-3">
                        <span className="px-2 py-0.5 rounded-full bg-rose-50 text-rose-700 font-medium">
                          No
                        </span>
                      </td>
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
        <div className="space-y-1">
          <div>
            <strong>Metric Definitions:</strong> <strong>NewRowSynthesis</strong> — share of synthetic rows not
            exactly matching any member record (1.0 = no exact match). <strong>DCRBaselineProtection</strong> —
            compares nearest-neighbour distances against a random baseline (higher = more protected).{" "}
            <strong>DisclosureProtection</strong> — attribute inference risk from quasi-identifiers; displays Unavailable
            when quasi-identifiers and sensitive columns have not been configured for this dataset.
          </div>
          <div>
            <strong>MIA:</strong> Balanced split-calibrated empirical Membership Inference Attack. Threshold
            selected solely on a disjoint calibration split; ROC-AUC and Advantage reported on an independent
            test split. Baseline: ROC-AUC = 0.50, Advantage = 0.00 (random guessing).
          </div>
          <div>
            <strong>Formal DP:</strong> None of these metrics constitute a formal Differential Privacy guarantee.
            Configure quasi-identifiers and sensitive columns per dataset in Dataset Explorer to enable
            DisclosureProtection evaluation.
          </div>
        </div>
      </section>
    </div>
  );
}
