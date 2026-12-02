import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Play, Info } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import {
  fetchMlTargetRecommendations,
  listDatasets,
  listJobs,
  listMlUtilityEvaluations,
  runMlUtilityEvaluation,
} from "../api";

export function MlUtilityPage({ token }: { token: string }) {
  const [selectedDataset, setSelectedDataset] = useState<string>("builtin");
  const [selectedJobIds, setSelectedJobIds] = useState<string[]>([]);
  const [targetColumn, setTargetColumn] = useState<string>("");
  const [taskType, setTaskType] = useState<"classification" | "regression">("regression");
  const [algorithm, setAlgorithm] = useState<string>("random_forest");
  const [randomSeed, setRandomSeed] = useState<number>(42);
  const [runError, setRunError] = useState<string | null>(null);
  const queryClient = useQueryClient();

  const { data: datasets = [] } = useQuery({
    queryKey: ["datasets", ""],
    queryFn: () => listDatasets(token),
  });

  // Default to the newest uploaded dataset if the user has one
  useEffect(() => {
    if (selectedDataset === "builtin" && datasets.length > 0) {
      setSelectedDataset(datasets[0].id);
    }
  }, [datasets.length]);

  const { data: jobs = [] } = useQuery({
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

  const { data: targetInfo } = useQuery({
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

  const { data: evaluations = [], isLoading: evalsLoading } = useQuery({
    queryKey: ["ml-utility-evals", selectedDataset],
    queryFn: () => listMlUtilityEvaluations(token, selectedDataset),
    refetchInterval: (query) => {
      const list = query.state.data ?? [];
      const hasActive = list.some((e) => e.status === "pending" || e.status === "running");
      return hasActive ? 3000 : false;
    },
  });

  const runMutation = useMutation({
    mutationFn: () =>
      runMlUtilityEvaluation(token, {
        job_ids: selectedJobIds,
        target_column: targetColumn,
        task_type: taskType,
        algorithm,
        random_seed: randomSeed,
      }),
    onSuccess: () => {
      setRunError(null);
      void queryClient.invalidateQueries({ queryKey: ["ml-utility-evals", selectedDataset] });
    },
    onError: (err) => {
      setRunError(err instanceof Error ? err.message : "Failed to run ML utility evaluation.");
    },
  });

  const completedEvals = evaluations.filter((e) => e.status === "completed");
  const failedEvals = evaluations.filter((e) => e.status === "failed");

  const activeTaskEvals = completedEvals.filter(
    (e) => e.task_type === taskType && e.target_column === targetColumn && e.algorithm === algorithm
  );
  const chartData = activeTaskEvals.flatMap<Record<string, string | number>>((e) => {
    if (taskType === "classification") {
      return [
        {
          label: `TRTR (${e.target_column})`,
          accuracy: e.trtr_metrics.accuracy ?? 0,
          macro_f1: e.trtr_metrics.macro_f1 ?? 0,
        },
        {
          label: `${e.model_name} TSTR`,
          accuracy: e.tstr_metrics.accuracy ?? 0,
          macro_f1: e.tstr_metrics.macro_f1 ?? 0,
        },
      ];
    }
    return [
      {
        label: `TRTR (${e.target_column})`,
        r2: e.trtr_metrics.r2 ?? 0,
      },
      {
        label: `${e.model_name} TSTR`,
        r2: e.tstr_metrics.r2 ?? 0,
      },
    ];
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Downstream ML Utility (TRTR vs. TSTR)</h1>
        <p className="text-sm text-slate-500">
          Leak-free evaluation on any dataset: synthesizers are trained strictly on the real training split and evaluated
          against the same untouched real test partition.
        </p>
      </div>

      <section className="bg-white rounded-xl border border-slate-200 p-5 space-y-4">
        <h2 className="text-base font-semibold text-slate-900">Configure ML Utility Experiment</h2>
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
                  {d.name} ({d.row_count} rows)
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
              ML Algorithm &amp; Seed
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
              <input
                type="number"
                aria-label="Random Seed"
                value={randomSeed}
                onChange={(e) => setRandomSeed(Number(e.target.value))}
                className="w-20 px-2.5 py-2 rounded-lg border border-slate-300 text-sm"
              />
            </div>
          </div>
        </div>

        <div>
          <span className="block text-xs font-medium text-slate-600 mb-1.5">
            Select Completed Generation Experiments to Evaluate ({datasetJobs.length} available)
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
                      {j.model_type_display} ({j.id.slice(0, 6)})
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

      {failedEvals.length > 0 && (
        <section className="space-y-2">
          {failedEvals.map((fe) => (
            <div key={fe.id} className="p-3 rounded-lg bg-rose-50 border border-rose-200 text-rose-800 text-xs">
              <strong>
                {fe.model_name} ({fe.target_column}, {fe.task_type}) failed:
              </strong>{" "}
              {fe.error_message}
            </div>
          ))}
        </section>
      )}

      {chartData.length > 0 && (
        <section className="bg-white rounded-xl border border-slate-200 p-5">
          <h2 className="text-base font-semibold text-slate-900 mb-4">
            TRTR Baseline vs. TSTR Comparison ({taskType === "classification" ? "Accuracy & Macro-F1" : "R² Score"})
          </h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                <YAxis domain={taskType === "classification" ? [0, 1] : [-0.5, 1]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                {taskType === "classification" ? (
                  <>
                    <Bar dataKey="accuracy" name="Accuracy" fill="#0d9488" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="macro_f1" name="Macro-F1" fill="#0f172a" radius={[6, 6, 0, 0]} />
                  </>
                ) : (
                  <Bar dataKey="r2" name="R² Score" fill="#0d9488" radius={[6, 6, 0, 0]} />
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
                <th className="px-4 py-3">Model / Job</th>
                <th className="px-4 py-3">Target &amp; Task</th>
                <th className="px-4 py-3">Algorithm / Seed</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-4 py-3">TRTR Metrics</th>
                <th className="px-4 py-3">TSTR Metrics</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {evalsLoading ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-slate-500">
                    Loading ML utility evaluations...
                  </td>
                </tr>
              ) : evaluations.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-4 py-6 text-slate-500">
                    Evaluation not yet run for this dataset. Select a target and click "Run ML Utility Evaluation" above.
                  </td>
                </tr>
              ) : (
                evaluations.map((ev) => (
                  <tr key={ev.id}>
                    <td className="px-4 py-3 font-semibold text-slate-900">
                      {ev.model_name}{" "}
                      <span className="text-slate-400">({String(ev.generation_job).slice(0, 6)})</span>
                    </td>
                    <td className="px-4 py-3">
                      {ev.target_column} <span className="text-slate-500">({ev.task_type})</span>
                    </td>
                    <td className="px-4 py-3 text-slate-600">
                      {ev.algorithm} · seed {ev.random_seed}
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`px-2 py-0.5 rounded-full font-medium ${
                          ev.status === "completed"
                            ? "bg-emerald-50 text-emerald-700"
                            : ev.status === "failed"
                            ? "bg-rose-50 text-rose-700"
                            : "bg-amber-50 text-amber-700"
                        }`}
                      >
                        {ev.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-700">
                      {ev.task_type === "regression"
                        ? `R²=${ev.trtr_metrics.r2 ?? "—"}, RMSE=${ev.trtr_metrics.rmse ?? "—"}, MAE=${ev.trtr_metrics.mae ?? "—"}`
                        : `Acc=${ev.trtr_metrics.accuracy ?? "—"}, F1=${ev.trtr_metrics.macro_f1 ?? "—"}, AUC=${ev.trtr_metrics.roc_auc ?? "—"}`}
                    </td>
                    <td className="px-4 py-3 text-slate-700">
                      {ev.task_type === "regression"
                        ? `R²=${ev.tstr_metrics.r2 ?? "—"}, RMSE=${ev.tstr_metrics.rmse ?? "—"}, MAE=${ev.tstr_metrics.mae ?? "—"}`
                        : `Acc=${ev.tstr_metrics.accuracy ?? "—"}, F1=${ev.tstr_metrics.macro_f1 ?? "—"}, AUC=${ev.tstr_metrics.roc_auc ?? "—"}`}
                    </td>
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
          <strong>Metric Guide:</strong> <strong>TRTR</strong> (Train on Real, Test on Real) is the real-data baseline.{" "}
          <strong>TSTR</strong> (Train on Synthetic, Test on Real) measures how well synthetic records preserve
          predictive signal for unseen real data. Regression reports MAE, RMSE (lower is better), and R² (higher is
          better, max 1.0). Classification reports Accuracy, Precision, Recall, Macro-F1, and ROC-AUC (higher is better).
        </div>
      </section>
    </div>
  );
}
