"use client";

import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type TooltipContentProps,
} from "recharts";
import type { CorrelationVsInterventionSchema } from "@/lib/api";

interface CorrelationChartProps {
  items: CorrelationVsInterventionSchema[];
  onSelectVariable: (variable: string) => void;
}

function ComparisonTooltip({ active, payload, label }: TooltipContentProps) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-lg bg-[#19191B] border border-[#EDEDED]/15 px-3 py-2 text-xs shadow-xl space-y-1">
      <p className="font-mono font-medium text-[#EDEDED]">{String(label ?? "")}</p>
      {payload.map((entry, idx) => (
        <div key={idx} className="flex items-center justify-between gap-4">
          <span className="text-[#A1A1A6]">{String(entry.name ?? "")}</span>
          <span className="font-mono tabular-nums text-[#EDEDED]">
            {typeof entry.value === "number" ? `${entry.value.toFixed(1)}%` : "—"}
          </span>
        </div>
      ))}
    </div>
  );
}

export function CorrelationChart({ items, onSelectVariable }: CorrelationChartProps) {
  const data = useMemo(() => {
    return [...items]
      .sort(
        (a, b) =>
          Math.abs(b.interventional_risk_reduction) +
          Math.abs(b.observational_correlation) -
          (Math.abs(a.interventional_risk_reduction) + Math.abs(a.observational_correlation)),
      )
      .slice(0, 8)
      .map((item) => ({
        variable: item.variable,
        obsCorrPct: Number((Math.abs(item.observational_correlation) * 100).toFixed(1)),
        causalEffectPct: Number((Math.abs(item.interventional_risk_reduction) * 100).toFixed(1)),
        controllable: item.controllable,
      }));
  }, [items]);

  if (data.length === 0) return null;

  return (
    <section
      aria-label="Correlation vs Interventional Causal Effect"
      className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-medium text-[#EDEDED]">
          Correlation |r| vs. Interventional Risk Reduction
        </h2>
        <div className="flex flex-wrap gap-1.5">
          {data.map((d) => (
            <button
              key={d.variable}
              type="button"
              onClick={() => onSelectVariable(d.variable)}
              className="rounded-md bg-[#111113] border border-[#EDEDED]/[0.08] hover:border-[#38BDF8]/50 px-2.5 py-1 text-xs font-mono text-[#A1A1A6] hover:text-[#EDEDED] transition-colors duration-150 cursor-pointer"
            >
              {d.variable}
            </button>
          ))}
        </div>
      </div>

      <div className="h-[220px] w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3">
        <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 640, height: 200 }}>
          <BarChart data={data} margin={{ top: 10, right: 12, left: 4, bottom: 4 }}>
            <CartesianGrid stroke="rgba(237,237,237,0.05)" strokeDasharray="3 3" />
            <XAxis
              dataKey="variable"
              tick={{ fill: "#A1A1A6", fontSize: 11 }}
              tickLine={false}
              axisLine={{ stroke: "rgba(237,237,237,0.08)" }}
            />
            <YAxis
              domain={[0, 100]}
              tick={{ fill: "#85858B", fontSize: 11 }}
              tickLine={false}
              axisLine={false}
              width={44}
              tickFormatter={(v: number) => `${v}%`}
            />
            <Tooltip content={(props) => <ComparisonTooltip {...props} />} />
            <Legend wrapperStyle={{ fontSize: 12, color: "#A1A1A6" }} />
            <Bar
              dataKey="obsCorrPct"
              name="Level 1: |Correlation|"
              fill="rgba(237, 237, 237, 0.22)"
              radius={[4, 4, 0, 0]}
              isAnimationActive={false}
            />
            <Bar
              dataKey="causalEffectPct"
              name="Level 2: do(±30%) Risk Δ"
              fill="#38BDF8"
              radius={[4, 4, 0, 0]}
              isAnimationActive={false}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
