"use client";

import {
  Activity,
  Compass,
  GitFork,
  ShieldCheck,
  Sliders,
  Target,
  X,
} from "lucide-react";
import type { HealthResponse } from "@/lib/api";

export type NavView =
  | "overview"
  | "dag"
  | "whatif"
  | "telemetry"
  | "recourse"
  | "audit";

interface SidebarNavProps {
  activeView: NavView;
  onSelectView: (view: NavView) => void;
  latestHazard: number | null;
  health: HealthResponse | null;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{
  id: NavView;
  label: string;
  icon: typeof Compass;
}> = [
  { id: "overview", label: "Causal Overview", icon: Compass },
  { id: "dag", label: "Dynamic DAG", icon: GitFork },
  { id: "whatif", label: "What-If Lab", icon: Sliders },
  { id: "telemetry", label: "Telemetry Stream", icon: Activity },
  { id: "recourse", label: "Minimal Recourse", icon: Target },
  { id: "audit", label: "Refutation Audit", icon: ShieldCheck },
];

export function SidebarNav({
  activeView,
  onSelectView,
  latestHazard,
  health,
  mobileOpen,
  onCloseMobile,
}: SidebarNavProps) {
  const hazardPct = latestHazard !== null ? latestHazard * 100 : null;
  const hazardHigh = hazardPct !== null && hazardPct >= 50;
  const dbHealthy = Boolean(health?.duckdb_connected && health?.sqlite_connected);

  const navContent = (
    <div className="flex h-full w-60 flex-col justify-between bg-[#0F0F10] border-r border-[#EDEDED]/[0.08] p-4">
      <div>
        {/* Brand Lockup — flat geometric mark + wordmark */}
        <div className="flex items-center justify-between px-2 py-1">
          <div className="flex items-center gap-2.5">
            <svg
              viewBox="0 0 24 24"
              className="h-5 w-5 text-[#EDEDED] shrink-0"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              aria-hidden="true"
            >
              <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2" />
              <circle cx="12" cy="12" r="2.5" fill="#38BDF8" stroke="none" />
            </svg>
            <span className="text-[16px] leading-none font-medium tracking-tight text-[#EDEDED]">
              CausalTwin
            </span>
          </div>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="lg:hidden rounded-lg p-1.5 text-[#85858B] hover:text-[#EDEDED] transition-colors duration-150"
          >
            <X className="h-4 w-4" strokeWidth={1.5} aria-hidden="true" />
          </button>
        </div>

        {/* Navigation Section */}
        <nav aria-label="Primary dashboard views" className="mt-6 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectView(item.id);
                  onCloseMobile();
                }}
                aria-current={active ? "page" : undefined}
                className={`relative w-full h-9 flex items-center gap-2.5 rounded-lg px-2.5 text-left text-[14px] transition-colors duration-150 cursor-pointer ${
                  active
                    ? "bg-[#232325] text-[#EDEDED] font-medium shadow-[inset_0_1px_0_rgba(237,237,237,0.08)]"
                    : "text-[#A1A1A6] font-normal hover:text-[#EDEDED] hover:bg-[#19191B]"
                }`}
              >
                {active && (
                  <span
                    className="absolute left-0 top-2 bottom-2 w-0.5 rounded-full bg-[#38BDF8]"
                    aria-hidden="true"
                  />
                )}
                <span className="inline-flex w-4 items-center justify-center shrink-0">
                  <Icon
                    className={`h-4 w-4 ${active ? "text-[#EDEDED]" : "text-[#85858B]"}`}
                    strokeWidth={1.5}
                    aria-hidden="true"
                  />
                </span>
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom System Status */}
      <div className="rounded-xl bg-[#19191B] border border-[#EDEDED]/[0.08] p-4 space-y-2">
        <p className="text-xs font-normal text-[#85858B]">
          System status
        </p>
        <div className="flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full shrink-0 ${
              !health
                ? "bg-[#E5A00D]"
                : hazardHigh
                  ? "bg-[#E5484D]"
                  : "bg-[#4CC38A]"
            }`}
            aria-hidden="true"
          />
          <span className="text-[13px] font-medium text-[#EDEDED] tabular-nums">
            {!health
              ? "Connecting API"
              : hazardHigh
                ? `Hazard ${hazardPct?.toFixed(1)}%`
                : "Operational"}
          </span>
        </div>
        <p className="text-xs font-mono tabular-nums text-[#85858B]">
          {health
            ? `DuckDB ${dbHealthy ? "ok" : "down"} · v${health.version}`
            : "localhost:8000"}
        </p>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block shrink-0 lg:sticky lg:top-0 lg:h-screen">
        {navContent}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 h-full">{navContent}</aside>
        </div>
      )}
    </>
  );
}
