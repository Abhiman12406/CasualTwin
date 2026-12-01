"use client";

import { useMemo, useState } from "react";
import {
  Database,
  GitBranch,
  Menu,
  Play,
  RefreshCw,
  Search,
  Square,
  Upload,
  X,
} from "lucide-react";
import type {
  DatasetInfo,
  DatasetSource,
  RunSummary,
  StreamConnectionStatus,
  UploadRunParams,
} from "@/lib/api";
import { CsvUploadModal } from "@/components/CsvUploadModal";

interface RunControlsProps {
  datasets: DatasetInfo[];
  runs: RunSummary[];
  activeRun: RunSummary | null;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  selectedSource: DatasetSource;
  selectedScenario: string;
  seed: number;
  onSelectConnector: (source: DatasetSource, scenario: string) => void;
  onSeedChange: (seed: number) => void;
  onSelectRun: (runId: string) => void;
  onLoadConnector: () => Promise<void>;
  onRunDiscovery: () => Promise<void>;
  onUploadRun: (params: UploadRunParams) => Promise<RunSummary>;
  streamStatus: StreamConnectionStatus;
  isStreaming: boolean;
  onToggleStream: () => void;
  isBusy: boolean;
  onOpenMobileNav?: () => void;
}

const STREAM_BADGE_MAP: Record<
  StreamConnectionStatus,
  { label: string; dotClass: string }
> = {
  live: {
    label: "Live WS",
    dotClass: "bg-[#4CC38A]",
  },
  connecting: {
    label: "Connecting",
    dotClass: "bg-[#38BDF8]",
  },
  reconnecting: {
    label: "Reconnecting",
    dotClass: "bg-[#E5A00D]",
  },
  polling: {
    label: "Polling",
    dotClass: "bg-[#E5A00D]",
  },
  completed: {
    label: "Replayed",
    dotClass: "bg-[#4CC38A]",
  },
  error: {
    label: "WS error",
    dotClass: "bg-[#E5484D]",
  },
  idle: {
    label: "Stream",
    dotClass: "bg-[#4CC38A]",
  },
};

export function RunControls({
  datasets,
  runs,
  activeRun,
  searchQuery,
  onSearchChange,
  selectedSource,
  selectedScenario,
  seed,
  onSelectConnector,
  onSeedChange,
  onSelectRun,
  onLoadConnector,
  onRunDiscovery,
  onUploadRun,
  streamStatus,
  isStreaming,
  onToggleStream,
  isBusy,
  onOpenMobileNav,
}: RunControlsProps) {
  const [uploadOpen, setUploadOpen] = useState(false);

  const connectorOptions = useMemo(() => {
    if (datasets.length === 0) {
      return [
        {
          key: "synthetic::valve_stiction",
          source: "synthetic" as DatasetSource,
          scenario: "valve_stiction",
          label: "Synthetic · valve_stiction",
        },
        {
          key: "tep::idv4_cooling_water",
          source: "tep" as DatasetSource,
          scenario: "idv4_cooling_water",
          label: "TEP (53 ch) · idv4_cooling_water",
        },
        {
          key: "tep::idv1_feed_ratio",
          source: "tep" as DatasetSource,
          scenario: "idv1_feed_ratio",
          label: "TEP (53 ch) · idv1_feed_ratio",
        },
        {
          key: "cmapss::FD001_turbofan",
          source: "cmapss" as DatasetSource,
          scenario: "FD001_turbofan",
          label: "NASA C-MAPSS · FD001_turbofan",
        },
        {
          key: "swat::p1_tank_overflow_attack",
          source: "swat" as DatasetSource,
          scenario: "p1_tank_overflow_attack",
          label: "SWaT (51 tags) · p1_tank_overflow",
        },
      ];
    }
    return datasets.flatMap((ds) =>
      ds.scenarios.map((scenario) => ({
        key: `${ds.dataset_id}::${scenario}`,
        source: ds.dataset_id as DatasetSource,
        scenario,
        label: `${ds.name.split("(")[0].trim()} · ${scenario}`,
      })),
    );
  }, [datasets]);

  const currentConnectorKey = `${selectedSource}::${selectedScenario}`;
  const badge = STREAM_BADGE_MAP[streamStatus];

  return (
    <>
      <header className="sticky top-0 z-30 border-b border-[#EDEDED]/[0.08] bg-[#141415]/95 backdrop-blur-sm px-6 py-3">
        <div className="flex flex-wrap xl:flex-nowrap items-center justify-between gap-3">
          {/* Left: Mobile Drawer Trigger + Search */}
          <div className="flex items-center gap-2 flex-1 min-w-[160px] xl:max-w-[210px]">
            {onOpenMobileNav && (
              <button
                type="button"
                onClick={onOpenMobileNav}
                aria-label="Open navigation menu"
                className="lg:hidden inline-flex h-9 w-9 items-center justify-center rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] text-[#A1A1A6] hover:text-[#EDEDED] transition-colors duration-150"
              >
                <Menu className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
              </button>
            )}
            <div className="relative flex-1">
              <Search
                className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-[#85858B]"
                strokeWidth={1.5}
                aria-hidden="true"
              />
              <input
                type="search"
                aria-label="Search variables or scenarios"
                value={searchQuery}
                onChange={(e) => onSearchChange(e.target.value)}
                placeholder="Search variables"
                className="w-full h-9 rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] pl-9 pr-8 text-[13px] text-[#EDEDED] placeholder:text-[#85858B] focus:outline-none focus:border-[#38BDF8] transition-colors duration-150"
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => onSearchChange("")}
                  aria-label="Clear search filter"
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#85858B] hover:text-[#EDEDED] transition-colors duration-150"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
                </button>
              )}
            </div>
          </div>

          {/* Right: Dataset/Run Cluster + Stream + Discovery CTA */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] px-3 h-9 gap-2">
              <Database className="h-4 w-4 text-[#85858B] shrink-0" strokeWidth={1.5} aria-hidden="true" />
              <label htmlFor="connector-select" className="sr-only">
                Dataset and scenario
              </label>
              <select
                id="connector-select"
                value={currentConnectorKey}
                onChange={(e) => {
                  const [src, sc] = e.target.value.split("::");
                  if (src && sc) {
                    onSelectConnector(src as DatasetSource, sc);
                  }
                }}
                className="bg-transparent text-[13px] text-[#EDEDED] focus:outline-none cursor-pointer pr-1 max-w-[145px]"
              >
                {connectorOptions.map((opt) => (
                  <option
                    key={opt.key}
                    value={opt.key}
                    className="bg-[#19191B] text-[#EDEDED]"
                  >
                    {opt.label}
                  </option>
                ))}
              </select>

              <span className="h-4 w-px bg-[#EDEDED]/[0.08]" aria-hidden="true" />

              <label htmlFor="run-seed-input" className="text-xs text-[#85858B]">
                Seed
              </label>
              <input
                id="run-seed-input"
                type="number"
                min={0}
                max={999999}
                value={seed}
                onChange={(e) => {
                  const v = Number.parseInt(e.target.value, 10);
                  onSeedChange(Number.isFinite(v) && v >= 0 ? v : 42);
                }}
                className="w-10 bg-transparent text-[13px] font-mono tabular-nums text-[#EDEDED] focus:outline-none"
              />

              <button
                type="button"
                disabled={isBusy}
                onClick={() => void onLoadConnector()}
                className="rounded-md bg-[#232325] hover:bg-[#2E2E32] border border-[#EDEDED]/[0.08] px-2.5 py-1 text-xs font-medium text-[#EDEDED] transition-colors duration-150 disabled:opacity-50 cursor-pointer"
                title="Load selected dataset and discover DAG"
              >
                Load
              </button>
            </div>

            {runs.length > 0 && (
              <div className="flex items-center rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] px-3 h-9 gap-2">
                <label htmlFor="persisted-run-select" className="text-xs text-[#85858B]">
                  Run
                </label>
                <select
                  id="persisted-run-select"
                  value={activeRun?.run_id ?? ""}
                  onChange={(e) => {
                    if (e.target.value) onSelectRun(e.target.value);
                  }}
                  className="bg-transparent text-[13px] font-mono text-[#EDEDED] focus:outline-none cursor-pointer max-w-[132px]"
                >
                  {runs.map((r) => (
                    <option
                      key={r.run_id}
                      value={r.run_id}
                      className="bg-[#19191B] text-[#EDEDED]"
                    >
                      {r.run_id} ({r.dataset_source})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              className="inline-flex h-9 items-center gap-2 rounded-lg bg-[#19191B] border border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 px-3 text-[13px] font-medium text-[#EDEDED] transition-colors duration-150 cursor-pointer shrink-0"
            >
              <Upload className="h-4 w-4 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              <span>Upload CSV</span>
            </button>

            <button
              type="button"
              onClick={onToggleStream}
              disabled={!activeRun}
              aria-pressed={isStreaming}
              title={
                isStreaming
                  ? "Stop WebSocket telemetry stream"
                  : "Stream live telemetry replay via /ws/stream"
              }
              className={`inline-flex h-9 items-center gap-2 rounded-lg border px-3 text-[13px] font-medium transition-colors duration-150 cursor-pointer disabled:opacity-40 shrink-0 ${
                isStreaming
                  ? "bg-[#232325] border-[#38BDF8]/50 text-[#EDEDED]"
                  : "bg-[#19191B] border-[#EDEDED]/[0.08] hover:border-[#EDEDED]/20 text-[#A1A1A6] hover:text-[#EDEDED]"
              }`}
            >
              <span className={`h-2 w-2 rounded-full ${badge.dotClass}`} aria-hidden="true" />
              <span className="tabular-nums">{badge.label}</span>
              {isStreaming ? (
                <Square className="h-3.5 w-3.5 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              ) : (
                <Play className="h-3.5 w-3.5 text-[#85858B]" strokeWidth={1.5} aria-hidden="true" />
              )}
            </button>

            {/* Primary CTA: off-white on dark per tokens */}
            <button
              type="button"
              disabled={isBusy || !activeRun}
              onClick={() => void onRunDiscovery()}
              className="inline-flex h-9 items-center gap-2 rounded-lg bg-[#EDEDED] hover:bg-white disabled:opacity-50 px-4 text-[13px] font-medium text-[#141415] transition-colors duration-150 cursor-pointer shrink-0"
            >
              {isBusy ? (
                <RefreshCw className="h-4 w-4 animate-spin" strokeWidth={1.5} aria-hidden="true" />
              ) : (
                <GitBranch className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
              )}
              <span>{isBusy ? "Discovering" : "Run Discovery"}</span>
            </button>
          </div>
        </div>
      </header>

      <CsvUploadModal
        isOpen={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUpload={onUploadRun}
      />
    </>
  );
}
