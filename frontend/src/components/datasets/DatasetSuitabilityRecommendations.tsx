import { AlertTriangle, Info } from "lucide-react";
import type { DatasetProfile } from "../../types";
import type { ReadinessAssessment } from "../../utils/readinessAssessment";
import {
  assessDatasetSuitability,
  type RecommendationSeverity,
} from "../../utils/datasetSuitability";

const severityStyles: Record<RecommendationSeverity, { label: string; className: string }> = {
  high: { label: "High priority", className: "bg-rose-100 text-rose-800" },
  moderate: { label: "Review", className: "bg-amber-100 text-amber-800" },
  low: { label: "Consider", className: "bg-slate-100 text-slate-700" },
};

const modelStyles: Record<
  ReadinessAssessment["modelRecommendations"][number]["suitability"],
  { label: string; className: string }
> = {
  recommended: { label: "Candidate", className: "bg-emerald-100 text-emerald-800" },
  caution: { label: "Compare with caution", className: "bg-amber-100 text-amber-800" },
  not_recommended: { label: "Not suitable yet", className: "bg-slate-100 text-slate-700" },
};

interface DatasetSuitabilityRecommendationsProps {
  profile: DatasetProfile;
  readiness: ReadinessAssessment;
}

export function DatasetSuitabilityRecommendations({
  profile,
  readiness,
}: DatasetSuitabilityRecommendationsProps) {
  const suitability = assessDatasetSuitability(profile, readiness);
  const readinessLabel = {
    ready: "Appears structurally ready",
    caution: "Review detected issues",
    not_ready: "Important structural issues",
  }[readiness.level];

  return (
    <section aria-labelledby="dataset-suitability-title" className="space-y-4">
      <header>
        <h3 id="dataset-suitability-title" className="text-sm font-semibold text-slate-900">
          Dataset suitability recommendations
        </h3>
        <p className="mt-1 text-xs text-slate-600">
          Profile-based guidance for review before generating synthetic data. Recommendations do not change the
          uploaded dataset.
        </p>
      </header>

      <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] font-medium text-slate-500">Data quality readiness</p>
          <p className="mt-1 text-sm font-semibold text-slate-800">{readinessLabel}</p>
        </div>
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] font-medium text-slate-500">Model suitability</p>
          <p className="mt-1 text-sm font-semibold text-slate-800">Heuristic candidates below</p>
        </div>
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] font-medium text-slate-500">Privacy risk</p>
          <p className="mt-1 text-sm font-semibold text-slate-800">Not measured by this profile</p>
        </div>
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
          <p className="text-[11px] font-medium text-slate-500">Downstream ML utility</p>
          <p className="mt-1 text-sm font-semibold text-slate-800">Requires separate evaluation</p>
        </div>
      </div>

      {!suitability.profileComplete && (
        <div role="status" className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
          <p>
            Column-level profiling is incomplete. Recommendations below use only the available profile fields and
            should be treated as partial.
          </p>
        </div>
      )}

      {suitability.dataCharacteristics.length > 0 && (
        <div className="rounded-lg border border-slate-200 p-3">
          <h4 className="text-xs font-semibold text-slate-800">Profiled data characteristics</h4>
          <ul className="mt-1 grid gap-x-4 gap-y-1 text-xs text-slate-600 sm:grid-cols-2">
            {suitability.dataCharacteristics.map((characteristic) => (
              <li key={characteristic}>{characteristic}</li>
            ))}
          </ul>
        </div>
      )}

      {suitability.columnDistributions.length > 0 && (
        <div className="rounded-lg border border-slate-200 p-3">
          <h4 className="text-xs font-semibold text-slate-800">Profiled feature distributions</h4>
          <ul className="mt-1 grid gap-x-4 gap-y-1 text-xs text-slate-600 sm:grid-cols-2">
            {suitability.columnDistributions.map((distribution) => (
              <li key={distribution}>{distribution}</li>
            ))}
          </ul>
        </div>
      )}

      <div>
        <h4 className="mb-2 text-xs font-semibold text-slate-800">Preprocessing actions to consider</h4>
        <ul className="space-y-2">
          {suitability.preprocessingRecommendations.map((item) => {
            const severity = severityStyles[item.severity];
            return (
              <li key={item.issue} className="rounded-lg border border-slate-200 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h5 className="text-sm font-semibold text-slate-900">{item.issue}</h5>
                  <span className={`rounded-full px-2 py-1 text-[10px] font-semibold ${severity.className}`}>
                    {severity.label}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-600"><strong>Detected:</strong> {item.evidence}</p>
                <p className="mt-1 text-xs text-slate-600"><strong>Why it matters:</strong> {item.whyItMatters}</p>
                <p className="mt-1 text-xs text-slate-700"><strong>Suggested action:</strong> {item.action}</p>
                <p className="mt-1 text-[11px] font-medium text-slate-500">
                  {item.beforeGeneration ? "Review before generation" : "Optional review"}
                </p>
              </li>
            );
          })}
        </ul>
      </div>

      <div>
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h4 className="text-xs font-semibold text-slate-800">Generation model comparison</h4>
          <p className="text-[11px] text-slate-500">Candidate labels are heuristics, not performance predictions.</p>
        </div>
        <ul className="grid gap-3 md:grid-cols-3">
          {suitability.modelRecommendations.map((model) => {
            const style = modelStyles[model.suitability];
            return (
              <li key={model.model} className="rounded-lg border border-slate-200 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h5 className="text-sm font-semibold text-slate-900">{model.label}</h5>
                  <span className={`rounded-full px-2 py-1 text-[10px] font-semibold ${style.className}`}>
                    {style.label}
                  </span>
                </div>
                <p className="mt-2 text-xs leading-relaxed text-slate-600">{model.reason}</p>
                <details className="mt-2 text-xs text-slate-600">
                  <summary className="cursor-pointer font-semibold text-teal-800">
                    Advantages, limitations &amp; considerations
                  </summary>
                  <p className="mt-2 font-semibold text-slate-700">Potential advantages</p>
                  <ul className="mt-1 list-inside list-disc space-y-1">
                    {model.advantages.map((item) => <li key={item}>{item}</li>)}
                  </ul>
                  <p className="mt-2 font-semibold text-slate-700">Limitations</p>
                  <ul className="mt-1 list-inside list-disc space-y-1">
                    {model.limitations.map((item) => <li key={item}>{item}</li>)}
                  </ul>
                  <p className="mt-2"><strong>Consider:</strong> {model.consider}</p>
                </details>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
        <div className="flex items-start gap-2">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" aria-hidden="true" />
          <div>
            <h4 className="text-xs font-semibold text-slate-800">Scope and profiling limitations</h4>
            <ul className="mt-1 list-inside list-disc space-y-1 text-[11px] text-slate-600">
              {suitability.profilingLimitations.map((limitation) => <li key={limitation}>{limitation}</li>)}
            </ul>
            <p className="mt-2 text-[11px] text-slate-600">
              The readiness score above is a rule-based heuristic, not a scientifically validated measure. Privacy
              risk and downstream utility require their own evaluation; these recommendations do not imply formal
              differential privacy protection.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
