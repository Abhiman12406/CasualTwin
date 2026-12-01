"use client";

import { useMemo, useState } from "react";
import {
  AlertCircle,
  GitCompare,
  Play,
  Scissors,
  Sliders,
} from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  type TooltipContentProps,
} from "recharts";
import type { GraphNodeSchema, SimulationResponse } from "@/lib/api";

interface ComparisonPair {
  actuator: SimulationResponse;
  symptom: SimulationResponse;
}

interface WhatIfLabProps {
  runId: string | null;
  nodes: GraphNodeSchema[];
  targetVar: string;
  selectedVariable: string;
  onSelectVariable: (variable: string) => void;
  deltaPct: number;
  onDeltaPctChange: (delta: number) => void;
  safetyThreshold: number;
  simulation: SimulationResponse | null;
  comparison: ComparisonPair | null;
  isSimulating: boolean;
  error: string | null;
  onSimulate: (opts?: {
    variable?: string;
    deltaPct?: number;
    horizonSteps?: number;
    nRollouts?: number;
  }) => Promise<void>;
  onRunComparison: () => Promise<void>;
}

interface RolloutPoint {
  step: number;
  baselineMean: number;
  intervenedMean: number;
  intervenedBand: [number, number];
  p05: number;
  p95: number;
  symptomMean?: number;
}

function toPercent(v: number): number {
  return Number((v * 100).toFixed(2));
}

function WhatIfTooltip({ active, payload, label }: TooltipContentProps) {
  if (!active || !payload || payload.length === 0) return null;
  const row = payload[0]?.payload as RolloutPoint | undefined;
  if (!row) return null;

  return (
    <div className="rounded-lg bg-[#19191B] border border-[#EDEDED]/15 px-3 py-2 shadow-xl text-xs space-y-1">
      <p className="font-mono text-xs text-[#85858B] mb-1">
        Horizon t+{String(label ?? row.step)}
      </p>
      <div className="flex items-center justify-between gap-4">
        <span className="text-[#A1A1A6]">Baseline mean</span>
        <span className="font-mono tabular-nums text-[#EDEDED]">
          {row.baselineMean.toFixed(1)}%
        </span>
      </div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-[#38BDF8]">Intervened mean</span>
        <span className="font-mono tabular-nums font-medium text-[#38BDF8]">
          {row.intervenedMean.toFixed(1)}%
        </span>
      </div>
      <div className="flex items-center justify-between gap-4">
        <span className="text-[#85858B]">90% interval</span>
        <span className="font-mono tabular-nums text-[#A1A1A6]">
          {row.p05.toFixed(1)}% – {row.p95.toFixed(1)}%
        </span>
      </div>
      {row.symptomMean !== undefined && (
        <div className="flex items-center justify-between gap-4 pt-1 border-t border-[#EDEDED]/[0.08]">
          <span className="text-[#E5A00D]">Symptom do(-30%)</span>
          <span className="font-mono tabular-nums text-[#E5A00D]">
            {row.symptomMean.toFixed(1)}%
          </span>
        </div>
      )}
    </div>
  );
}

const PRESET_DELTAS = [-50, -30, -15, 0, 15, 30];

export function WhatIfLab({
  runId,
  nodes,
  targetVar,
  selectedVariable,
  onSelectVariable,
  deltaPct,
  onDeltaPctChange,
  safetyThreshold,
  simulation,
  comparison,
  isSimulating,
  error,
  onSimulate,
  onRunComparison,
}: WhatIfLabProps) {
  const [horizonSteps, setHorizonSteps] = useState(30);
  const [nRollouts, setNRollouts] = useState(100);

  const selectableNodes = useMemo(() => {
    const nonTarget = nodes.filter((n) => n.id !== targetVar);
    return nonTarget.sort((a, b) => {
      if (a.controllable !== b.controllable) return a.controllable ? -1 : 1;
      return a.tier - b.tier || a.id.localeCompare(b.id);
    });
  }, [nodes, targetVar]);

  const activeNodeMeta = useMemo(
    () => nodes.find((n) => n.id === selectedVariable) ?? null,
    [nodes, selectedVariable],
  );

  const chartData = useMemo<RolloutPoint[]>(() => {
    const activeSim = simulation;
    if (!activeSim) return [];

    const base = activeSim.baseline_trajectory;
    const inter = activeSim.intervened_trajectory;
    const sym = comparison?.symptom.intervened_trajectory;

    return base.steps.map((step, i) => {
      const p05 = toPercent(inter.p05[i] ?? inter.mean[i]);
      const p95 = toPercent(inter.p95[i] ?? inter.mean[i]);
      const point: RolloutPoint = {
        step,
        baselineMean: toPercent(base.mean[i]),
        intervenedMean: toPercent(inter.mean[i]),
        intervenedBand: [Math.min(p05, p95), Math.max(p05, p95)],
        p05: Math.min(p05, p95),
        p95: Math.max(p05, p95),
      };
      if (sym && i < sym.mean.length) {
        point.symptomMean = toPercent(sym.mean[i]);
      }
      return point;
    });
  }, [simulation, comparison]);

  const isSymptomOrReadOnly = activeNodeMeta ? !activeNodeMeta.controllable : false;
  const lineAccent = isSymptomOrReadOnly ? "#E5A00D" : "#38BDF8";

  return (
    <section
      aria-label="What-If Intervention Lab"
      className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col gap-4"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-base font-medium text-[#EDEDED]">
          What-If Intervention Lab
        </h2>

        {simulation && (
          <span
            className={`inline-flex items-center rounded-md border px-2.5 py-1 text-xs font-mono tabular-nums ${
              isSymptomOrReadOnly
                ? "bg-[#111113] border-[#E5A00D]/35 text-[#E5A00D]"
                : "bg-[#111113] border-[#38BDF8]/35 text-[#38BDF8]"
            }`}
          >
            do({simulation.variable} = {simulation.intervened_value.toFixed(1)}
            {activeNodeMeta?.unit ? ` ${activeNodeMeta.unit}` : ""})
          </span>
        )}
      </div>

      {/* Controls Well */}
      <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-4 space-y-4">
        <div className="flex flex-wrap items-end gap-2">
          <div className="flex-1 min-w-[150px]">
            <label
              htmlFor="whatif-variable-select"
              className="block text-xs text-[#85858B] mb-1.5"
            >
              Intervention target
            </label>
            <select
              id="whatif-variable-select"
              value={selectedVariable}
              onChange={(e) => onSelectVariable(e.target.value)}
              className="w-full h-9 rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] px-3 text-[13px] text-[#EDEDED] focus:outline-none focus:border-[#38BDF8] cursor-pointer"
            >
              {selectableNodes.map((n) => (
                <option key={n.id} value={n.id} className="bg-[#19191B] text-[#EDEDED]">
                  {n.id} · {n.controllable ? "Actuator (controllable)" : `${n.role} (read-only)`}
                </option>
              ))}
            </select>
          </div>

          <div className="w-[92px] shrink-0">
            <label
              htmlFor="whatif-horizon-select"
              className="block text-xs text-[#85858B] mb-1.5"
            >
              Horizon
            </label>
            <select
              id="whatif-horizon-select"
              value={horizonSteps}
              onChange={(e) => setHorizonSteps(Number(e.target.value))}
              className="w-full h-9 rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] px-2.5 text-[13px] font-mono text-[#EDEDED] focus:outline-none focus:border-[#38BDF8] cursor-pointer"
            >
              {[15, 30, 50, 80].map((h) => (
                <option key={h} value={h} className="bg-[#19191B]">
                  {h} steps
                </option>
              ))}
            </select>
          </div>

          <div className="w-[92px] shrink-0">
            <label
              htmlFor="whatif-rollouts-select"
              className="block text-xs text-[#85858B] mb-1.5"
            >
              MC rollouts
            </label>
            <select
              id="whatif-rollouts-select"
              value={nRollouts}
              onChange={(e) => setNRollouts(Number(e.target.value))}
              className="w-full h-9 rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] px-2.5 text-[13px] font-mono text-[#EDEDED] focus:outline-none focus:border-[#38BDF8] cursor-pointer"
            >
              {[50, 100, 200].map((n) => (
                <option key={n} value={n} className="bg-[#19191B]">
                  {n} paths
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={!runId || !selectedVariable || isSimulating}
            onClick={() =>
              void onSimulate({
                variable: selectedVariable,
                deltaPct,
                horizonSteps,
                nRollouts,
              })
            }
            className="inline-flex h-9 shrink-0 items-center gap-2 rounded-lg bg-[#EDEDED] hover:bg-white disabled:opacity-50 px-4 text-[13px] font-medium text-[#141415] transition-colors duration-150 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" strokeWidth={1.5} aria-hidden="true" />
            <span>{isSimulating ? "Simulating" : "Simulate"}</span>
          </button>
        </div>

        {/* Delta Slider + Presets */}
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="whatif-delta-slider"
              className="inline-flex items-center gap-2 text-xs text-[#A1A1A6]"
            >
              <Sliders className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              <span>Intervention shift (Δ%)</span>
            </label>
            <span className="font-mono tabular-nums text-[13px] font-medium text-[#EDEDED]">
              {deltaPct >= 0 ? "+" : ""}
              {deltaPct}%
            </span>
          </div>

          <input
            id="whatif-delta-slider"
            type="range"
            min={-90}
            max={150}
            step={5}
            value={deltaPct}
            onChange={(e) => onDeltaPctChange(Number(e.target.value))}
            onPointerUp={() => {
              if (runId && selectedVariable) {
                void onSimulate({
                  variable: selectedVariable,
                  deltaPct,
                  horizonSteps,
                  nRollouts,
                });
              }
            }}
            onKeyUp={(e) => {
              if (
                (e.key === "ArrowLeft" ||
                  e.key === "ArrowRight" ||
                  e.key === "Home" ||
                  e.key === "End") &&
                runId &&
                selectedVariable
              ) {
                void onSimulate({
                  variable: selectedVariable,
                  deltaPct,
                  horizonSteps,
                  nRollouts,
                });
              }
            }}
            className="w-full causal-slider"
          />

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex flex-wrap items-center gap-1.5">
              {PRESET_DELTAS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  onClick={() => {
                    onDeltaPctChange(preset);
                    if (runId && selectedVariable) {
                      void onSimulate({
                        variable: selectedVariable,
                        deltaPct: preset,
                        horizonSteps,
                        nRollouts,
                      });
                    }
                  }}
                  className={`rounded-md border px-2 py-1 text-xs font-mono tabular-nums transition-colors duration-150 cursor-pointer ${
                    deltaPct === preset
                      ? "bg-[#232325] border-[#38BDF8]/60 text-[#38BDF8]"
                      : "bg-[#19191B] border-[#EDEDED]/[0.08] text-[#A1A1A6] hover:text-[#EDEDED]"
                  }`}
                >
                  {preset > 0 ? `+${preset}%` : `${preset}%`}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={!runId || isSimulating}
              onClick={() => void onRunComparison()}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#19191B] hover:bg-[#232325] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-3 text-xs font-medium text-[#A1A1A6] hover:text-[#EDEDED] transition-colors duration-150 disabled:opacity-40 cursor-pointer"
            >
              <GitCompare className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              <span>Compare Root Cause vs Symptom (-30%)</span>
            </button>
          </div>
        </div>
      </div>

      {/* Level 1 vs Level 2 Comparison Banner */}
      {comparison && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 rounded-lg bg-[#111113] border border-[#EDEDED]/[0.08] p-3 text-xs">
          <div className="flex items-center justify-between gap-2 rounded-md bg-[#19191B] border border-[#EDEDED]/[0.08] px-3 py-2">
            <div>
              <p className="text-xs text-[#38BDF8] font-medium">
                Root cause · do({comparison.actuator.variable} -30%)
              </p>
              <p className="text-[#A1A1A6] mt-0.5 font-mono tabular-nums">
                Risk {(comparison.actuator.baseline_final_risk * 100).toFixed(1)}% →{" "}
                <span className="text-[#4CC38A] font-medium">
                  {(comparison.actuator.intervened_final_risk * 100).toFixed(1)}%
                </span>
              </p>
            </div>
            <span className="font-mono tabular-nums text-sm font-medium text-[#4CC38A]">
              -{(comparison.actuator.risk_reduction * 100).toFixed(1)}%
            </span>
          </div>

          <div className="flex items-center justify-between gap-2 rounded-md bg-[#19191B] border border-[#EDEDED]/[0.08] px-3 py-2">
            <div>
              <p className="text-xs text-[#E5A00D] font-medium">
                Symptom · do({comparison.symptom.variable} -30%)
              </p>
              <p className="text-[#A1A1A6] mt-0.5 font-mono tabular-nums">
                Risk {(comparison.symptom.baseline_final_risk * 100).toFixed(1)}% →{" "}
                <span className="text-[#E5A00D] font-medium">
                  {(comparison.symptom.intervened_final_risk * 100).toFixed(1)}%
                </span>
              </p>
            </div>
            <span className="font-mono tabular-nums text-sm font-medium text-[#E5A00D]">
              {(comparison.symptom.risk_reduction * 100).toFixed(1)}%
            </span>
          </div>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg bg-[#E5484D]/10 border border-[#E5484D]/30 px-3 py-2 text-xs text-[#EDEDED]"
        >
          <AlertCircle className="h-4 w-4 text-[#E5484D] shrink-0 mt-0.5" strokeWidth={1.5} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Monte Carlo Rollout Chart */}
      {chartData.length === 0 ? (
        <div className="h-[256px] flex items-center justify-center rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06]">
          <p className="text-xs text-[#85858B]">
            Select a variable or click Simulate to run Monte Carlo rollouts
          </p>
        </div>
      ) : (
        <div className="h-[260px] w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3">
          <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 520, height: 240 }}>
            <ComposedChart
              data={chartData}
              margin={{ top: 12, right: 16, left: 4, bottom: 4 }}
            >
              <CartesianGrid stroke="rgba(237,237,237,0.05)" strokeDasharray="3 3" />
              <XAxis
                dataKey="step"
                tick={{ fill: "#85858B", fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: "rgba(237,237,237,0.08)" }}
                tickFormatter={(s: number) => `+${s}`}
              />
              <YAxis
                domain={[0, 100]}
                tick={{ fill: "#85858B", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                width={44}
                tickFormatter={(v: number) => `${v}%`}
              />
              <Tooltip content={(props) => <WhatIfTooltip {...props} />} />

              <ReferenceLine
                y={safetyThreshold * 100}
                stroke="#E5484D"
                strokeDasharray="4 4"
                strokeOpacity={0.7}
                label={{
                  value: `${Math.round(safetyThreshold * 100)}% limit`,
                  position: "insideTopRight",
                  fill: "#E5484D",
                  fontSize: 11,
                }}
              />

              <Area
                type="monotone"
                dataKey="intervenedBand"
                stroke="none"
                fill={lineAccent}
                fillOpacity={0.14}
                dot={false}
                activeDot={false}
                isAnimationActive={false}
              />

              <Line
                type="monotone"
                dataKey="baselineMean"
                name="Baseline mean"
                stroke="#85858B"
                strokeWidth={1.5}
                strokeDasharray="5 4"
                dot={false}
                isAnimationActive={false}
              />

              {comparison && (
                <Line
                  type="monotone"
                  dataKey="symptomMean"
                  name={`do(${comparison.symptom.variable} -30%)`}
                  stroke="#E5A00D"
                  strokeWidth={1.75}
                  strokeDasharray="3 3"
                  dot={false}
                  isAnimationActive={false}
                />
              )}

              <Line
                type="monotone"
                dataKey="intervenedMean"
                name={`do(${simulation?.variable ?? selectedVariable})`}
                stroke={lineAccent}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Outcome & Pearl Graphical Surgery Footer */}
      {simulation && (
        <div className="space-y-3 pt-1">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] px-3 py-2.5">
              <p className="text-xs text-[#85858B]">Baseline risk</p>
              <p className="text-sm font-mono tabular-nums font-medium text-[#EDEDED] mt-1">
                {(simulation.baseline_final_risk * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] px-3 py-2.5">
              <p className="text-xs text-[#85858B]">Intervened risk</p>
              <p
                className={`text-sm font-mono tabular-nums font-medium mt-1 ${
                  simulation.intervened_final_risk < safetyThreshold
                    ? "text-[#4CC38A]"
                    : "text-[#E5A00D]"
                }`}
              >
                {(simulation.intervened_final_risk * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] px-3 py-2.5">
              <p className="text-xs text-[#85858B]">Risk reduction</p>
              <p className="text-sm font-mono tabular-nums font-medium text-[#38BDF8] mt-1">
                {simulation.risk_reduction >= 0 ? "-" : "+"}
                {Math.abs(simulation.risk_reduction * 100).toFixed(1)}%
              </p>
            </div>
            <div className="rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] px-3 py-2.5">
              <p className="text-xs text-[#85858B]">E-value / RR</p>
              <p className="text-sm font-mono tabular-nums font-medium text-[#EDEDED] mt-1">
                {simulation.e_value.toFixed(2)}{" "}
                <span className="text-xs text-[#85858B]">
                  (RR {simulation.relative_risk_ratio.toFixed(2)})
                </span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs text-[#A1A1A6]">
            <Scissors className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
            <span>Graphical surgery:</span>
            {simulation.mutilated_edges_removed.length === 0 ? (
              <span className="text-[#85858B]">
                No incoming edges (exogenous tier-0 driver)
              </span>
            ) : (
              simulation.mutilated_edges_removed.map(([src, dst]) => (
                <span
                  key={`${src}-${dst}`}
                  className="rounded-md bg-[#111113] border border-[#E5484D]/30 px-2 py-0.5 font-mono text-xs text-[#E5484D]"
                >
                  {src} → {dst}
                </span>
              ))
            )}
          </div>
        </div>
      )}
    </section>
  );
}
