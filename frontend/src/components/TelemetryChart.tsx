"use client";

import { useMemo, useState } from "react";
import { Activity, AlertTriangle, Radio, RotateCcw } from "lucide-react";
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
import type {
  DiscreteEventRecord,
  StreamConnectionStatus,
  TelemetryPoint,
  TelemetryResponse,
} from "@/lib/api";

interface TelemetryChartProps {
  telemetry: TelemetryResponse | null;
  targetVar: string;
  streamedPoints: TelemetryPoint[];
  streamedEvents: DiscreteEventRecord[];
  isStreaming: boolean;
  streamStatus: StreamConnectionStatus;
  onStartReplay: () => void;
  onStopReplay: () => void;
  selectedVariable?: string;
}

const CHANNEL_COLORS = ["#38BDF8", "#4CC38A", "#A1A1A6", "#E5A00D", "#85858B"];

function formatTickValue(val: number): string {
  if (Math.abs(val) >= 1000) return val.toFixed(0);
  if (Math.abs(val) >= 10) return val.toFixed(1);
  return val.toFixed(2);
}

function TelemetryTooltip({
  active,
  payload,
  label,
}: TooltipContentProps) {
  if (!active || !payload || payload.length === 0) return null;

  return (
    <div className="rounded-lg bg-[#19191B] border border-[#EDEDED]/15 px-3 py-2 shadow-xl text-xs">
      <p className="font-mono text-xs text-[#85858B] mb-1.5">
        t = {typeof label === "number" ? `${label.toFixed(1)}s` : String(label ?? "")}
      </p>
      <div className="space-y-1">
        {payload.map((entry, idx) => {
          const name = String(entry.name ?? entry.dataKey ?? "");
          const raw = entry.value;
          const numVal = typeof raw === "number" ? raw : Number(raw);
          const isRisk = String(entry.dataKey) === "__target_risk_pct";
          return (
            <div key={`${name}-${idx}`} className="flex items-center justify-between gap-4">
              <span className="flex items-center gap-1.5 text-[#A1A1A6]">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: entry.color ?? "#38BDF8" }}
                />
                {name}
              </span>
              <span className="font-mono tabular-nums font-medium text-[#EDEDED]">
                {Number.isFinite(numVal)
                  ? isRisk
                    ? `${numVal.toFixed(1)}%`
                    : formatTickValue(numVal)
                  : "—"}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function TelemetryChart({
  telemetry,
  targetVar,
  streamedPoints,
  streamedEvents,
  isStreaming,
  streamStatus,
  onStartReplay,
  onStopReplay,
  selectedVariable,
}: TelemetryChartProps) {
  const [viewMode, setViewMode] = useState<"auto" | "full">("auto");
  const [userChannels, setUserChannels] = useState<string[] | null>(null);

  const defaultChannels = useMemo(() => {
    if (!telemetry) return [];
    const nonTarget = telemetry.channels.filter((c) => c !== targetVar);
    const meta = telemetry.node_metadata;
    const priority = [...nonTarget].sort((a, b) => {
      const aSel = a === selectedVariable ? 100 : 0;
      const bSel = b === selectedVariable ? 100 : 0;
      if (aSel !== bSel) return bSel - aSel;
      const aCtrl = meta[a]?.controllable ? 10 : 0;
      const bCtrl = meta[b]?.controllable ? 10 : 0;
      if (aCtrl !== bCtrl) return bCtrl - aCtrl;
      return (meta[a]?.tier ?? 1) - (meta[b]?.tier ?? 1);
    });
    return priority.slice(0, 3);
  }, [telemetry, targetVar, selectedVariable]);

  const activeChannels = useMemo(() => {
    if (!telemetry) return [];
    if (userChannels && userChannels.length > 0) {
      const valid = userChannels.filter((c) => telemetry.channels.includes(c) && c !== targetVar);
      if (valid.length > 0) return valid;
    }
    return defaultChannels;
  }, [telemetry, userChannels, defaultChannels, targetVar]);

  const usingStreamBuffer =
    viewMode === "auto" && (isStreaming || (streamStatus === "completed" && streamedPoints.length > 0));

  const displayedPoints = useMemo(() => {
    if (usingStreamBuffer && streamedPoints.length > 0) {
      return streamedPoints;
    }
    return telemetry?.points ?? [];
  }, [usingStreamBuffer, streamedPoints, telemetry]);

  const displayedEvents = useMemo(() => {
    if (usingStreamBuffer && streamedPoints.length > 0) {
      return streamedEvents;
    }
    return telemetry?.events ?? [];
  }, [usingStreamBuffer, streamedPoints.length, streamedEvents, telemetry]);

  const chartData = useMemo(() => {
    return displayedPoints.map((pt) => {
      const row: Record<string, number> = {
        timestamp_s: pt.timestamp_s,
      };
      for (const ch of activeChannels) {
        if (ch in pt.values) {
          row[ch] = pt.values[ch];
        }
      }
      const rawRisk = pt.values[targetVar];
      if (typeof rawRisk === "number") {
        row.__target_risk_pct = rawRisk <= 1.05 ? rawRisk * 100.0 : rawRisk;
      }
      return row;
    });
  }, [displayedPoints, activeChannels, targetVar]);

  const addableChannels = useMemo(() => {
    if (!telemetry) return [];
    return telemetry.channels.filter((c) => c !== targetVar && !activeChannels.includes(c));
  }, [telemetry, targetVar, activeChannels]);

  const toggleChannel = (ch: string) => {
    const base = activeChannels;
    if (base.includes(ch)) {
      if (base.length <= 1) return;
      setUserChannels(base.filter((item) => item !== ch));
    } else {
      setUserChannels([...base, ch].slice(0, 5));
    }
  };

  return (
    <section
      aria-label="Multi-Channel Telemetry and Failure Hazard"
      className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-5 flex flex-col gap-4"
    >
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-base font-medium text-[#EDEDED]">
            Telemetry & Failure Hazard
          </h2>
          <span className="text-xs font-mono tabular-nums text-[#85858B]">
            {displayedPoints.length}/{telemetry?.total_points ?? 0} pts
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {usingStreamBuffer && (
            <button
              type="button"
              onClick={() => setViewMode("full")}
              className="h-8 rounded-lg bg-[#232325] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-3 text-xs text-[#A1A1A6] hover:text-[#EDEDED] transition-colors duration-150 cursor-pointer"
            >
              Show full window
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              setViewMode("auto");
              if (isStreaming) {
                onStopReplay();
              } else {
                onStartReplay();
              }
            }}
            disabled={!telemetry}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[#232325] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-3 text-xs font-medium text-[#EDEDED] transition-colors duration-150 disabled:opacity-40 cursor-pointer"
          >
            {isStreaming ? (
              <>
                <Radio className="h-4 w-4 text-[#4CC38A]" strokeWidth={1.5} aria-hidden="true" />
                <span>Stop stream</span>
              </>
            ) : (
              <>
                <RotateCcw className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
                <span>Replay WS</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Channel Filter Chips */}
      {telemetry && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded-md bg-[#111113] border border-[#E5484D]/30 px-2 py-1 text-xs font-mono text-[#E5484D]">
            <span className="h-1.5 w-1.5 rounded-full bg-[#E5484D]" aria-hidden="true" />
            {targetVar} (%)
          </span>
          {activeChannels.map((ch, idx) => {
            const color = CHANNEL_COLORS[idx % CHANNEL_COLORS.length];
            const isCtrl = telemetry.node_metadata[ch]?.controllable;
            return (
              <button
                key={ch}
                type="button"
                onClick={() => toggleChannel(ch)}
                title="Click to toggle channel visibility"
                className="inline-flex items-center gap-1.5 rounded-md bg-[#111113] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-2 py-1 text-xs text-[#EDEDED] transition-colors duration-150 cursor-pointer"
              >
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: color }}
                  aria-hidden="true"
                />
                <span className="font-mono">{ch}</span>
                {isCtrl && <span className="text-[11px] text-[#38BDF8]">ctrl</span>}
              </button>
            );
          })}
          {addableChannels.length > 0 && activeChannels.length < 5 && (
            <select
              aria-label="Add telemetry channel"
              value=""
              onChange={(e) => {
                if (e.target.value) toggleChannel(e.target.value);
              }}
              className="rounded-md bg-[#111113] border border-[#EDEDED]/[0.08] px-2 py-1 text-xs text-[#A1A1A6] focus:outline-none cursor-pointer"
            >
              <option value="" className="bg-[#19191B]">
                + Channel ({addableChannels.length})
              </option>
              {addableChannels.map((ch) => (
                <option key={ch} value={ch} className="bg-[#19191B] text-[#EDEDED]">
                  {ch}
                </option>
              ))}
            </select>
          )}
        </div>
      )}

      {/* Chart Area */}
      {!telemetry || chartData.length === 0 ? (
        <div className="h-[260px] flex items-center justify-center rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06]">
          <div className="text-center space-y-1.5">
            <Activity className="h-4 w-4 mx-auto text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
            <p className="text-xs text-[#85858B]">Waiting for telemetry stream</p>
          </div>
        </div>
      ) : (
        <div className="h-[268px] w-full rounded-lg bg-[#111113] border border-[#EDEDED]/[0.06] p-3">
          <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 520, height: 250 }}>
            <ComposedChart
              data={chartData}
              margin={{ top: 12, right: 12, left: 4, bottom: 4 }}
            >
              <defs>
                <linearGradient id="hazardAreaGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#E5484D" stopOpacity={0.2} />
                  <stop offset="95%" stopColor="#E5484D" stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="rgba(237,237,237,0.05)" strokeDasharray="3 3" />
              <XAxis
                dataKey="timestamp_s"
                tick={{ fill: "#85858B", fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: "rgba(237,237,237,0.08)" }}
                tickFormatter={(v: number) => `${Math.round(v)}s`}
              />
              <YAxis
                yAxisId="left"
                tick={{ fill: "#85858B", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                width={42}
                tickFormatter={formatTickValue}
              />
              <YAxis
                yAxisId="risk"
                orientation="right"
                domain={[0, 100]}
                tick={{ fill: "#E5484D", fontSize: 11 }}
                tickLine={false}
                axisLine={false}
                width={38}
                tickFormatter={(v: number) => `${v}%`}
              />
              <Tooltip content={(props) => <TelemetryTooltip {...props} />} />

              <ReferenceLine
                yAxisId="risk"
                y={20}
                stroke="rgba(229, 72, 77, 0.45)"
                strokeDasharray="4 4"
                label={{
                  value: "20% limit",
                  position: "insideTopRight",
                  fill: "#E5484D",
                  fontSize: 11,
                }}
              />

              {displayedEvents.slice(0, 12).map((ev, i) => (
                <ReferenceLine
                  key={`${ev.event_type}-${ev.timestamp_s}-${i}`}
                  yAxisId="left"
                  x={ev.timestamp_s}
                  stroke="#85858B"
                  strokeOpacity={0.4}
                  strokeDasharray="3 3"
                />
              ))}

              <Area
                yAxisId="risk"
                type="monotone"
                dataKey="__target_risk_pct"
                name={`${targetVar} (%)`}
                stroke="#E5484D"
                strokeWidth={2}
                fill="url(#hazardAreaGrad)"
                isAnimationActive={false}
              />

              {activeChannels.map((ch, idx) => (
                <Line
                  key={ch}
                  yAxisId="left"
                  type="monotone"
                  dataKey={ch}
                  name={ch}
                  stroke={CHANNEL_COLORS[idx % CHANNEL_COLORS.length]}
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Discrete Events Strip */}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="inline-flex items-center gap-1.5 text-[#85858B]">
          <AlertTriangle className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
          Discrete events ({displayedEvents.length}):
        </span>
        {displayedEvents.length === 0 ? (
          <span className="text-[#85858B]">None in window</span>
        ) : (
          displayedEvents.slice(0, 4).map((ev, i) => (
            <span
              key={`${ev.event_type}-${ev.timestamp_s}-${i}`}
              className="rounded-md bg-[#111113] border border-[#EDEDED]/[0.08] px-2 py-0.5 font-mono text-xs text-[#A1A1A6]"
            >
              {ev.event_type} @ {ev.timestamp_s.toFixed(0)}s
            </span>
          ))
        )}
        {displayedEvents.length > 4 && (
          <span className="text-[#85858B] font-mono">+{displayedEvents.length - 4} more</span>
        )}
      </div>
    </section>
  );
}
