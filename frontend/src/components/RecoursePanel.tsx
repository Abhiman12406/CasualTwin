"use client";

import {
  AlertCircle,
  ArrowRight,
  ArrowUpRight,
  CheckCircle2,
  ClipboardCheck,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type {
  ExplainResponse,
  InterventionAuditSchema,
  RecommendResponse,
} from "@/lib/api";

interface RecoursePanelProps {
  recommendation: RecommendResponse | null;
  explanation: ExplainResponse | null;
  audits: InterventionAuditSchema[];
  safetyThreshold: number;
  onSafetyThresholdChange: (threshold: number) => void;
  onApplyRecommendation: (variable: string, deltaPct: number) => void;
  onRefreshAudit: () => Promise<void>;
  isLoading: boolean;
  error?: string | null;
  mode?: "all" | "recourse" | "audit";
}

export function RecoursePanel({
  recommendation,
  explanation,
  audits,
  safetyThreshold,
  onSafetyThresholdChange,
  onApplyRecommendation,
  onRefreshAudit,
  isLoading,
  error = null,
  mode = "all",
}: RecoursePanelProps) {
  const showRecourseCard = mode === "all" || mode === "recourse";
  const showAuditSuite = mode === "all" || mode === "audit";
  const heading =
    mode === "recourse"
      ? "Minimal Recourse"
      : mode === "audit"
        ? "Refutation Audit"
        : "Minimal Recourse & Confidence Audit";

  return (
    <section
      aria-label={heading}
      className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col gap-4"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-medium text-[#EDEDED]">
          {heading}
        </h2>

        <div className="flex items-center gap-2">
          <label htmlFor="safety-threshold-select" className="text-xs text-[#85858B]">
            Limit
          </label>
          <select
            id="safety-threshold-select"
            value={safetyThreshold}
            onChange={(e) => onSafetyThresholdChange(Number(e.target.value))}
            className="h-8 rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] px-2.5 text-xs font-mono text-[#EDEDED] focus:outline-none focus:border-[#38BDF8] cursor-pointer"
          >
            {[0.1, 0.15, 0.2, 0.25, 0.3].map((t) => (
              <option key={t} value={t} className="bg-[#19191B]">
                {Math.round(t * 100)}%
              </option>
            ))}
          </select>

          <button
            type="button"
            disabled={isLoading}
            onClick={() => void onRefreshAudit()}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#232325] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-3 text-xs font-medium text-[#EDEDED] transition-colors duration-150 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 text-[#85858B] ${isLoading ? "animate-spin" : ""}`}
              strokeWidth={1.5}
              aria-hidden="true"
            />
            <span>Audit</span>
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg bg-[#E5484D]/10 border border-[#E5484D]/30 px-3 py-2 text-xs text-[#EDEDED]"
        >
          <AlertCircle className="h-4 w-4 text-[#E5484D] shrink-0 mt-0.5" strokeWidth={1.5} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Minimal Actionable Recourse Card */}
      {showRecourseCard && (recommendation ? (
        <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-3 text-xs">
              <span
                className={`inline-flex items-center gap-1.5 font-medium ${
                  recommendation.feasible ? "text-[#4CC38A]" : "text-[#E5A00D]"
                }`}
              >
                {recommendation.feasible ? (
                  <CheckCircle2 className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
                ) : (
                  <ShieldAlert className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
                )}
                {recommendation.feasible ? "Feasible recourse" : "Best effort (bounded)"}
              </span>
              <span className="text-[#85858B] font-mono tabular-nums">
                target &lt; {(recommendation.safety_threshold * 100).toFixed(0)}%
              </span>
            </div>

            <button
              type="button"
              onClick={() =>
                onApplyRecommendation(recommendation.variable, recommendation.delta_pct)
              }
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#232325] hover:bg-[#2E2E32] border border-[#EDEDED]/[0.08] px-3 text-xs font-medium text-[#EDEDED] transition-colors duration-150 cursor-pointer"
            >
              <ArrowUpRight className="h-3.5 w-3.5 text-[#38BDF8]" strokeWidth={1.5} aria-hidden="true" />
              <span>Test in Lab</span>
            </button>
          </div>

          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <div>
              <p className="text-xs text-[#85858B]">Recommended controllable action</p>
              <p className="text-lg font-medium text-[#EDEDED] mt-1 font-mono tabular-nums">
                {recommendation.variable}{" "}
                <span className="text-[#38BDF8]">
                  {recommendation.delta_pct >= 0 ? "+" : ""}
                  {recommendation.delta_pct.toFixed(1)}%
                </span>
              </p>
              <p className="text-xs text-[#A1A1A6] font-mono tabular-nums mt-0.5">
                {recommendation.current_value.toFixed(2)}{" "}
                <ArrowRight className="inline h-3.5 w-3.5 mx-0.5 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />{" "}
                <span className="text-[#EDEDED]">{recommendation.target_value.toFixed(2)}</span>
              </p>
            </div>

            <div className="text-right">
              <p className="text-xs text-[#85858B]">Predicted risk</p>
              <p className="text-base font-mono tabular-nums font-medium text-[#4CC38A] mt-1">
                {(recommendation.baseline_risk * 100).toFixed(1)}% →{" "}
                {(recommendation.predicted_risk * 100).toFixed(1)}%
              </p>
              <p className="text-xs text-[#85858B] font-mono tabular-nums">
                Δ -{(recommendation.risk_reduction * 100).toFixed(1)}%
              </p>
            </div>
          </div>

          {recommendation.evaluated_candidates.length > 0 && (
            <div className="pt-3 border-t border-[#EDEDED]/[0.06] space-y-2">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {recommendation.evaluated_candidates.slice(0, 4).map((cand, i) => (
                  <div
                    key={`${cand.variable}-${i}`}
                    className="flex items-center justify-between rounded-md bg-[#19191B] border border-[#EDEDED]/[0.06] px-3 py-1.5 text-xs"
                  >
                    <span className="font-mono text-[#A1A1A6] truncate">
                      {cand.variable} ({cand.delta_pct >= 0 ? "+" : ""}
                      {cand.delta_pct.toFixed(0)}%)
                    </span>
                    <span
                      className={`font-mono tabular-nums ${
                        cand.feasible ? "text-[#4CC38A]" : "text-[#A1A1A6]"
                      }`}
                    >
                      {(cand.predicted_risk * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : !error ? (
        <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-4 text-xs text-[#85858B]">
          Run discovery to compute minimal controllable recourse.
        </div>
      ) : null)}

      {/* Refutation & Falsification Suite */}
      {showAuditSuite && explanation && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3">
              <div className="flex items-center justify-between">
                <span className="text-xs text-[#85858B]">Placebo test</span>
                {explanation.placebo_passed ? (
                  <CheckCircle2 className="h-4 w-4 text-[#4CC38A]" strokeWidth={1.5} aria-hidden="true" />
                ) : (
                  <XCircle className="h-4 w-4 text-[#E5484D]" strokeWidth={1.5} aria-hidden="true" />
                )}
              </div>
              <p className="text-sm font-mono tabular-nums font-medium text-[#EDEDED] mt-1">
                {explanation.placebo_effect.toFixed(4)}
              </p>
              <p className="text-xs text-[#85858B] mt-0.5">
                {explanation.placebo_passed ? "Passed (< 0.05)" : "Failed (>= 0.05)"}
              </p>
            </div>

            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3">
              <div className="flex items-center justify-between">
                <span className="text-xs text-[#85858B]">Confounder rob.</span>
                {explanation.confounder_passed ? (
                  <CheckCircle2 className="h-4 w-4 text-[#4CC38A]" strokeWidth={1.5} aria-hidden="true" />
                ) : (
                  <XCircle className="h-4 w-4 text-[#E5484D]" strokeWidth={1.5} aria-hidden="true" />
                )}
              </div>
              <p className="text-sm font-mono tabular-nums font-medium text-[#EDEDED] mt-1">
                {explanation.confounder_sensitivity_score.toFixed(3)}
              </p>
              <p className="text-xs text-[#85858B] mt-0.5">
                {explanation.confounder_passed ? "Stable (>= 0.70)" : "Sensitive (< 0.70)"}
              </p>
            </div>

            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3">
              <div className="flex items-center justify-between">
                <span className="text-xs text-[#85858B]">Protective E-val</span>
                <ShieldCheck className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              </div>
              <p className="text-sm font-mono tabular-nums font-medium text-[#EDEDED] mt-1">
                {explanation.e_value.toFixed(2)}
              </p>
              <p className="text-xs text-[#85858B] mt-0.5 font-mono tabular-nums">
                RR = {explanation.risk_ratio.toFixed(3)}
              </p>
            </div>
          </div>

          <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3.5 space-y-2.5 text-xs">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-[#85858B]">Causal diagnostic report</span>
              <span
                className={`text-xs font-medium ${
                  explanation.all_checks_passed ? "text-[#4CC38A]" : "text-[#E5A00D]"
                }`}
              >
                {explanation.all_checks_passed ? "All refutations passed" : "Review warnings"}
              </span>
            </div>

            <p className="text-[#A1A1A6] leading-relaxed">{explanation.summary}</p>

            {explanation.causal_paths.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="text-xs text-[#85858B] mr-1">Paths:</span>
                {explanation.causal_paths.slice(0, 3).map((path, idx) => (
                  <span
                    key={idx}
                    className="rounded-md bg-[#19191B] border border-[#EDEDED]/[0.08] px-2 py-0.5 font-mono text-xs text-[#38BDF8]"
                  >
                    {path.join(" → ")}
                  </span>
                ))}
              </div>
            )}

            {explanation.spurious_correlates.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-xs text-[#85858B] mr-1">Rejected symptoms:</span>
                {explanation.spurious_correlates.slice(0, 4).map((sp) => (
                  <span
                    key={sp.variable}
                    className="rounded-md bg-[#19191B] border border-[#EDEDED]/[0.08] px-2 py-0.5 font-mono text-xs text-[#A1A1A6]"
                  >
                    {sp.variable} (r={sp.observational_correlation.toFixed(2)}, do-Δ=
                    {(sp.interventional_risk_reduction * 100).toFixed(1)}%)
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {/* SQLite Audit Trail */}
      {showAuditSuite && audits.length > 0 && (
        <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3 space-y-2">
          <div className="flex items-center justify-between text-xs text-[#85858B]">
            <span className="inline-flex items-center gap-1.5">
              <ClipboardCheck className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              Persisted SQLite audits
            </span>
            <span className="font-mono tabular-nums">{audits.length}</span>
          </div>
          <div className="max-h-28 overflow-y-auto space-y-1 pr-1">
            {audits.slice(0, 6).map((a) => (
              <div
                key={a.audit_id}
                className="flex items-center justify-between gap-2 text-xs font-mono py-1 border-b border-[#EDEDED]/[0.04] last:border-0"
              >
                <span className="text-[#EDEDED] truncate">
                  do({a.variable} {a.delta_pct >= 0 ? "+" : ""}
                  {a.delta_pct.toFixed(0)}%)
                </span>
                <span className="text-[#85858B] tabular-nums shrink-0">
                  {(a.baseline_risk * 100).toFixed(0)}%→{(a.predicted_risk * 100).toFixed(0)}%
                  {a.e_value !== null ? ` · E=${a.e_value.toFixed(1)}` : ""}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
