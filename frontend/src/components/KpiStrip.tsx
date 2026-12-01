"use client";

import type {
  CausalGraphResponse,
  ExplainResponse,
  RecommendResponse,
  TelemetryResponse,
} from "@/lib/api";

interface KpiStripProps {
  telemetry: TelemetryResponse | null;
  graph: CausalGraphResponse | null;
  recommendation: RecommendResponse | null;
  explanation: ExplainResponse | null;
  targetVar: string;
}

export function KpiStrip({
  telemetry,
  graph,
  recommendation,
  explanation,
  targetVar,
}: KpiStripProps) {
  const pts = telemetry?.points ?? [];
  const latestRisk =
    pts.length > 0 ? (pts[pts.length - 1].values[targetVar] ?? null) : null;
  const earlyRisk =
    pts.length > 10 ? (pts[Math.floor(pts.length * 0.25)].values[targetVar] ?? null) : null;
  const riskDelta =
    latestRisk !== null && earlyRisk !== null ? (latestRisk - earlyRisk) * 100 : null;

  const cvi = graph?.correlation_vs_intervention ?? [];
  const controllableDrivers = cvi
    .filter((item) => item.controllable)
    .sort(
      (a, b) =>
        Math.abs(b.interventional_risk_reduction) - Math.abs(a.interventional_risk_reduction),
    );
  const topRoot = controllableDrivers[0] ?? null;

  const nonControllable = cvi
    .filter((item) => !item.controllable)
    .sort(
      (a, b) => Math.abs(b.observational_correlation) - Math.abs(a.observational_correlation),
    );
  const topSymptom =
    nonControllable.find((s) => s.variable.toLowerCase().includes("symptom")) ??
    nonControllable.find((s) => Math.abs(s.interventional_risk_reduction) < 0.05) ??
    nonControllable[0] ??
    null;

  const eValue = explanation?.e_value ?? null;
  const placeboPassed = explanation?.placebo_passed ?? null;

  const hazardPct = latestRisk !== null ? latestRisk * 100 : null;
  const rootPct = topRoot ? topRoot.interventional_risk_reduction * 100 : null;
  const symPct = topSymptom ? topSymptom.interventional_risk_reduction * 100 : null;

  return (
    <section
      aria-label="Key Causal Telemetry Indicators"
      className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
    >
      {/* 1. Failure hazard */}
      <div className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col justify-between gap-4">
        <p className="text-[13px] font-normal text-[#85858B]">
          Failure hazard
        </p>
        <p className="text-[28px] leading-none font-medium font-mono tabular-nums text-[#EDEDED]">
          {hazardPct !== null ? `${hazardPct.toFixed(1)}%` : "—"}
        </p>
        <div className="flex items-center gap-2 text-xs">
          <span
            className={`font-mono tabular-nums font-medium ${
              riskDelta !== null && riskDelta > 5 ? "text-[#E5484D]" : "text-[#4CC38A]"
            }`}
          >
            {riskDelta !== null
              ? `${riskDelta >= 0 ? "+" : "-"}${Math.abs(riskDelta).toFixed(1)}%`
              : "Live"}
          </span>
          <span className="text-[#85858B] truncate">
            {recommendation
              ? `recourse ${(recommendation.predicted_risk * 100).toFixed(1)}%`
              : "vs early window"}
          </span>
        </div>
      </div>

      {/* 2. Root cause effect */}
      <div className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col justify-between gap-4">
        <p className="text-[13px] font-normal text-[#85858B]">
          Root cause effect
        </p>
        <p className="text-[28px] leading-none font-medium font-mono tabular-nums text-[#EDEDED]">
          {rootPct !== null ? `${rootPct >= 0 ? "-" : "+"}${Math.abs(rootPct).toFixed(1)}%` : "—"}
        </p>
        <div className="flex items-center gap-2 text-xs font-mono tabular-nums">
          <span className="text-[#38BDF8] truncate">
            {topRoot ? topRoot.variable : "Pending"}
          </span>
          <span className="text-[#85858B] truncate">
            {topRoot ? `|r|=${Math.abs(topRoot.observational_correlation).toFixed(2)}` : "do(±30%)"}
          </span>
        </div>
      </div>

      {/* 3. Symptom effect */}
      <div className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col justify-between gap-4">
        <p className="text-[13px] font-normal text-[#85858B]">
          Symptom effect
        </p>
        <p className="text-[28px] leading-none font-medium font-mono tabular-nums text-[#EDEDED]">
          {symPct !== null ? `${Math.abs(symPct).toFixed(1)}%` : "—"}
        </p>
        <div className="flex items-center gap-2 text-xs font-mono tabular-nums">
          <span className="text-[#A1A1A6] truncate">
            {topSymptom ? topSymptom.variable : "No symptom"}
          </span>
          <span className="text-[#85858B] truncate">
            {topSymptom
              ? `|r|=${Math.abs(topSymptom.observational_correlation).toFixed(2)} spurious`
              : "read-only"}
          </span>
        </div>
      </div>

      {/* 4. E-value confidence */}
      <div className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col justify-between gap-4">
        <p className="text-[13px] font-normal text-[#85858B]">
          E-value confidence
        </p>
        <p className="text-[28px] leading-none font-medium font-mono tabular-nums text-[#EDEDED]">
          {eValue !== null ? eValue.toFixed(2) : "—"}
        </p>
        <div className="flex items-center gap-2 text-xs">
          <span
            className={`font-medium ${
              placeboPassed === true
                ? "text-[#4CC38A]"
                : placeboPassed === false
                  ? "text-[#E5484D]"
                  : "text-[#A1A1A6]"
            }`}
          >
            {placeboPassed === true
              ? "Placebo passed"
              : placeboPassed === false
                ? "Placebo warning"
                : "Audit pending"}
          </span>
          <span className="text-[#85858B] font-mono tabular-nums truncate">
            {explanation
              ? `rob. ${explanation.confounder_sensitivity_score.toFixed(2)}`
              : "VanderWeele-Ding"}
          </span>
        </div>
      </div>
    </section>
  );
}
