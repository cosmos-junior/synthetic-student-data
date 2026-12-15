import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { RotateCcw, Trash2, XCircle } from "lucide-react";
import { cancelJob, deleteJob, listJobs, listMlUtilityEvaluations, rerunJob } from "../api";
import { ExperimentComparisonPanel } from "../components/experiments/ExperimentComparisonPanel";

export function ExperimentsPage({ token }: { token: string }) {
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const queryClient = useQueryClient();

  const { data: jobs = [], isLoading } = useQuery({
    queryKey: ["jobs"],
    queryFn: () => listJobs(token),
    refetchInterval: (query) => {
      const list = query.state.data ?? [];
      const hasActive = list.some((j) =>
        ["pending", "queued", "profiling", "training", "sampling", "validating", "evaluating"].includes(j.status)
      );
      return hasActive ? 3000 : false;
    },
  });

  const completedJobs = useMemo(
    () => jobs.filter((job) => job.status === "completed"),
    [jobs]
  );
  const compared = useMemo(
    () => completedJobs.filter((job) => selectedIds.includes(job.id)),
    [completedJobs, selectedIds]
  );
  const comparedIds = useMemo(
    () => new Set(compared.map((job) => job.id)),
    [compared]
  );
  const {
    data: utilityEvaluations = [],
    isLoading: utilityLoading,
    error: utilityError,
  } = useQuery({
    queryKey: ["ml-utility-evals", "experiment-comparison"],
    queryFn: () => listMlUtilityEvaluations(token),
    enabled: compared.length >= 2,
    refetchInterval: (query) => {
      const results = query.state.data ?? [];
      return results.some(
        (evaluation) =>
          comparedIds.has(evaluation.generation_job) &&
          (evaluation.status === "pending" || evaluation.status === "running")
      )
        ? 3000
        : false;
    },
  });

  const rerunMutation = useMutation({
    mutationFn: (id: string) => rerunJob(token, id),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      void queryClient.invalidateQueries({ queryKey: ["evaluations"] });
      void queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
  });

  const cancelMutation = useMutation({
    mutationFn: (id: string) => cancelJob(token, id),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      void queryClient.invalidateQueries({ queryKey: ["evaluations"] });
    },
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => deleteJob(token, id),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
      void queryClient.invalidateQueries({ queryKey: ["evaluations"] });
      void queryClient.invalidateQueries({ queryKey: ["ml-utility-evals"] });
      void queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Experiment Tracking</h1>
        <p className="text-sm text-slate-500">
          Inspect past generation runs, compare completed experiments in detail, or re-run experiments.
        </p>
      </div>

      <section className="bg-white rounded-xl border border-slate-200 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 uppercase">
              <tr>
                <th className="px-3 py-3">Compare</th>
                <th className="px-3 py-3">Model</th>
                <th className="px-3 py-3">Dataset</th>
                <th className="px-3 py-3">Rows / Seed</th>
                <th className="px-3 py-3">Status</th>
                <th className="px-3 py-3">Duration</th>
                <th className="px-3 py-3">Quality</th>
                <th className="px-3 py-3">Eval Versions</th>
                <th className="px-3 py-3">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {isLoading ? (
                <tr>
                  <td colSpan={9} className="px-4 py-6 text-slate-500">
                    Loading experiments...
                  </td>
                </tr>
              ) : jobs.length === 0 ? (
                <tr>
                  <td colSpan={9} className="px-4 py-6 text-slate-500">
                    No experiments recorded yet.
                  </td>
                </tr>
              ) : (
                jobs.map((job) => (
                  <tr key={job.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2.5">
                      <input
                        aria-label={`Select experiment ${job.model_type_display} ${job.id.slice(0, 8)}`}
                        disabled={job.status !== "completed"}
                        type="checkbox"
                        checked={selectedIds.includes(job.id)}
                        onChange={(e) =>
                          setSelectedIds((prev) =>
                            e.target.checked
                              ? [...new Set([...prev, job.id])]
                              : prev.filter((x) => x !== job.id)
                          )
                        }
                      />
                      {job.status !== "completed" && (
                        <span className="ml-1 text-[10px] text-slate-400">Completed only</span>
                      )}
                    </td>
                    <td className="px-3 py-2.5 font-semibold text-slate-900">{job.model_type_display}</td>
                    <td className="px-3 py-2.5 text-slate-600">{job.dataset_name}</td>
                    <td className="px-3 py-2.5">
                      {job.num_rows} / seed {job.random_seed}
                    </td>
                    <td className="px-3 py-2.5">{job.status}</td>
                    <td className="px-3 py-2.5">{job.duration_seconds ? `${job.duration_seconds}s` : "—"}</td>
                    <td className="px-3 py-2.5">{job.evaluation_json?.fidelity?.quality_overall ?? "—"}</td>
                    <td className="px-3 py-2.5 text-slate-500">
                      {job.fidelity_eval_version ? `F:${job.fidelity_eval_version}` : "—"}
                      {job.privacy_eval_version ? ` P:${job.privacy_eval_version}` : ""}
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => rerunMutation.mutate(job.id)}
                          className="p-1.5 rounded text-teal-600 hover:bg-teal-50 cursor-pointer"
                          title="Re-run experiment"
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                        </button>
                        {["pending", "queued", "profiling", "training", "sampling", "validating", "evaluating"].includes(
                          job.status
                        ) && (
                          <button
                            type="button"
                            onClick={() => cancelMutation.mutate(job.id)}
                            className="p-1.5 rounded text-amber-600 hover:bg-amber-50 cursor-pointer"
                            title="Cancel"
                          >
                            <XCircle className="w-3.5 h-3.5" />
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => deleteMutation.mutate(job.id)}
                          className="p-1.5 rounded text-rose-600 hover:bg-rose-50 cursor-pointer"
                          title="Delete"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <ExperimentComparisonPanel
          experiments={compared}
          utilityEvaluations={utilityEvaluations}
          utilityLoading={utilityLoading}
          utilityError={utilityError}
          onRemoveExperiment={(id) =>
            setSelectedIds((previous) => previous.filter((selectedId) => selectedId !== id))
          }
        />
      </section>
    </div>
  );
}
