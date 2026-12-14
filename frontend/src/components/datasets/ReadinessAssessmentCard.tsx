import {
  AlertTriangle,
  CheckCircle2,
  Info,
  ShieldCheck,
} from "lucide-react";
import type { DatasetProfile } from "../../types";
import type {
  ReadinessIssue,
  ReadinessLevel,
  ModelRecommendation,
} from "../../utils/readinessAssessment";
import { assessDatasetReadiness } from "../../utils/readinessAssessment";

interface ReadinessAssessmentCardProps {
  profile: DatasetProfile;
}

const readinessStyles: Record<
  ReadinessLevel,
  { label: string; className: string; icon: typeof CheckCircle2 }
> = {
  ready: {
    label: "Ready",
    className: "border-emerald-200 bg-emerald-50 text-emerald-800",
    icon: CheckCircle2,
  },
  caution: {
    label: "Needs Attention",
    className: "border-amber-200 bg-amber-50 text-amber-800",
    icon: AlertTriangle,
  },
  not_ready: {
    label: "Not Ready",
    className: "border-rose-200 bg-rose-50 text-rose-800",
    icon: AlertTriangle,
  },
};

const issueStyles: Record<
  ReadinessIssue["severity"],
  { className: string; label: string }
> = {
  critical: {
    className: "border-rose-200 bg-rose-50 text-rose-800",
    label: "Critical",
  },
  warning: {
    className: "border-amber-200 bg-amber-50 text-amber-800",
    label: "Warning",
  },
  info: {
    className: "border-slate-200 bg-slate-50 text-slate-700",
    label: "Info",
  },
};

const modelStyles: Record<
  ModelRecommendation["suitability"],
  { className: string; label: string }
> = {
  recommended: {
    className: "bg-emerald-50 text-emerald-800",
    label: "Recommended",
  },
  caution: {
    className: "bg-amber-50 text-amber-800",
    label: "Use with caution",
  },
  not_recommended: {
    className: "bg-slate-100 text-slate-700",
    label: "Not recommended",
  },
};

export function ReadinessAssessmentCard({
  profile,
}: ReadinessAssessmentCardProps) {
  const assessment = assessDatasetReadiness(profile);
  const readiness = readinessStyles[assessment.level];
  const ReadinessIcon = readiness.icon;
  const hasColumnProfiles =
    Array.isArray(profile.columns) && profile.columns.length > 0;
  const positiveFindings = assessment.modelRecommendations.some(
    (model) => model.suitability === "recommended"
  );

  return (
    <section
      aria-labelledby="readiness-assessment-title"
      className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 sm:p-6"
    >
      <header className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <h2
            id="readiness-assessment-title"
            className="text-base font-semibold text-slate-900"
          >
            Synthetic Data Readiness
          </h2>
          <p className="mt-1 text-sm text-slate-600">{assessment.summary}</p>
        </div>
        <div
          className={`inline-flex w-fit shrink-0 items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${readiness.className}`}
          role="status"
        >
          <ReadinessIcon className="h-4 w-4" aria-hidden="true" />
          {readiness.label}
        </div>
      </header>

      <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
        <div className="flex items-end justify-between gap-3">
          <div>
            <p className="text-xs font-medium text-slate-500">Overall score</p>
            <p className="mt-1 text-3xl font-bold text-slate-900">
              {Number.isFinite(assessment.score) ? assessment.score : "—"}
              <span className="ml-1 text-sm font-medium text-slate-500">/ 100</span>
            </p>
          </div>
          {hasColumnProfiles && (
            <p className="text-right text-xs text-slate-500">
              Based on available dataset profiling
            </p>
          )}
        </div>
        <div
          className="mt-3 h-2 overflow-hidden rounded-full bg-slate-200"
          role="progressbar"
          aria-label="Dataset readiness score"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Number.isFinite(assessment.score) ? assessment.score : 0}
        >
          <div
            className={`h-full rounded-full ${
              assessment.level === "ready"
                ? "bg-emerald-500"
                : assessment.level === "caution"
                  ? "bg-amber-500"
                  : "bg-rose-500"
            }`}
            style={{
              width: `${Number.isFinite(assessment.score) ? assessment.score : 0}%`,
            }}
          />
        </div>
      </div>

      {!hasColumnProfiles && (
        <div className="flex items-start gap-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-700">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" aria-hidden="true" />
          <p>
            Column-level profiling details are unavailable. This assessment may
            be incomplete; refresh or re-profile the dataset for a fuller result.
          </p>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section aria-labelledby="readiness-positive-title" className="space-y-3">
          <h3
            id="readiness-positive-title"
            className="flex items-center gap-2 text-sm font-semibold text-slate-900"
          >
            <ShieldCheck className="h-4 w-4 text-emerald-600" aria-hidden="true" />
            Positive findings
          </h3>
          {positiveFindings ? (
            <p className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
              At least one model meets this assessment&apos;s baseline data-size
              and usable-column heuristics.
            </p>
          ) : (
            <p className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-sm text-slate-600">
              No positive model-fit findings could be confirmed from the
              available profiling information.
            </p>
          )}
        </section>

        <section aria-labelledby="readiness-issues-title" className="space-y-3">
          <h3
            id="readiness-issues-title"
            className="text-sm font-semibold text-slate-900"
          >
            Warnings &amp; data-quality findings
          </h3>
          {assessment.issues.length ? (
            <ul className="space-y-2">
              {assessment.issues.map((issue, index) => {
                const style = issueStyles[issue.severity];
                return (
                  <li
                    key={`${issue.title}-${index}`}
                    className={`rounded-lg border p-3 ${style.className}`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-sm font-semibold">{issue.title}</p>
                      <span className="text-[11px] font-semibold uppercase tracking-wide">
                        {style.label}
                      </span>
                    </div>
                    <p className="mt-1 text-sm">{issue.description}</p>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
              No major structural warnings were identified.
            </p>
          )}
        </section>
      </div>

      <section aria-labelledby="readiness-recommendations-title" className="space-y-3">
        <h3
          id="readiness-recommendations-title"
          className="text-sm font-semibold text-slate-900"
        >
          Actionable recommendations
        </h3>
        <ul className="list-inside list-disc space-y-1.5 text-sm text-slate-700">
          {assessment.recommendations.map((recommendation) => (
            <li key={recommendation}>{recommendation}</li>
          ))}
        </ul>
      </section>

      <section aria-labelledby="readiness-models-title" className="space-y-3">
        <div className="flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
          <h3
            id="readiness-models-title"
            className="text-sm font-semibold text-slate-900"
          >
            Generation model guidance
          </h3>
          <p className="text-xs text-slate-500">
            Heuristic guidance, not a guarantee of performance.
          </p>
        </div>
        <ul className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {assessment.modelRecommendations.map((model) => {
            const style = modelStyles[model.suitability];
            return (
              <li
                key={model.model}
                className="rounded-lg border border-slate-200 bg-white p-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-sm font-semibold text-slate-900">
                    {model.label}
                  </h4>
                  <span
                    className={`rounded-full px-2 py-1 text-[11px] font-semibold ${style.className}`}
                  >
                    {style.label}
                  </span>
                </div>
                <p className="mt-2 text-sm leading-relaxed text-slate-600">
                  {model.reason}
                </p>
              </li>
            );
          })}
        </ul>
      </section>
    </section>
  );
}
