"use client";

import { useState } from "react";
import { AlertCircle, RefreshCw } from "lucide-react";
import { SidebarNav, type NavView } from "@/components/SidebarNav";
import { RunControls } from "@/components/RunControls";
import { CausalGraphView } from "@/components/CausalGraphView";
import { KpiStrip } from "@/components/KpiStrip";
import { WhatIfLab } from "@/components/WhatIfLab";
import { TelemetryChart } from "@/components/TelemetryChart";
import { RecoursePanel } from "@/components/RecoursePanel";
import { CorrelationChart } from "@/components/CorrelationChart";
import { useCausalTwinSession } from "@/hooks/useCausalTwinSession";

export default function CausalTwinCommandCenter() {
  const [activeView, setActiveView] = useState<NavView>("overview");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const session = useCausalTwinSession();
  const {
    health,
    datasets,
    runs,
    activeRun,
    selectedSource,
    setSelectedSource,
    selectedScenario,
    setSelectedScenario,
    seed,
    setSeed,
    searchQuery,
    setSearchQuery,
    telemetry,
    graph,
    simulation,
    comparison,
    recommendation,
    explanation,
    audits,
    selectedVariable,
    setSelectedVariable,
    deltaPct,
    setDeltaPct,
    safetyThreshold,
    setSafetyThreshold,
    isBootstrapping,
    isBusy,
    isSimulating,
    isAuditing,
    globalError,
    simError,
    recourseError,
    streamStatus,
    isStreaming,
    streamedPoints,
    streamedEvents,
    bootstrapDashboard,
    startWsStream,
    stopWsStream,
    executeSimulation,
    handleLoadConnector,
    handleSelectExistingRun,
    handleRunDiscovery,
    handleUploadRun,
    handleSelectGraphVariable,
    handleRunComparison,
    handleRefreshAudit,
  } = session;

  const handleApplyRecommendation = (variable: string, recDelta: number) => {
    const rounded = Math.round(recDelta);
    setSelectedVariable(variable);
    setDeltaPct(rounded);
    if (activeView === "recourse" || activeView === "audit") {
      setActiveView("whatif");
    }
    if (activeRun) {
      void executeSimulation(activeRun.run_id, variable, rounded, activeRun.target_var);
    }
  };

  const pts = telemetry?.points ?? [];
  const targetVar = activeRun?.target_var ?? "Failure_Risk";
  const latestHazard =
    pts.length > 0 ? (pts[pts.length - 1].values[targetVar] ?? null) : null;

  const showKpis = activeView === "overview";
  const showDag = activeView === "overview" || activeView === "dag";
  const showWhatIf = activeView === "overview" || activeView === "whatif";
  const showTelemetry = activeView === "overview" || activeView === "telemetry";
  const showRecourse =
    activeView === "overview" || activeView === "recourse" || activeView === "audit";
  const recourseMode: "all" | "recourse" | "audit" =
    activeView === "recourse" ? "recourse" : activeView === "audit" ? "audit" : "all";
  const showCorrelation = activeView === "overview";

  return (
    <div className="min-h-screen flex bg-[#141415] text-[#EDEDED]">
      <SidebarNav
        activeView={activeView}
        onSelectView={setActiveView}
        latestHazard={latestHazard}
        health={health}
        mobileOpen={mobileNavOpen}
        onCloseMobile={() => setMobileNavOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <RunControls
          datasets={datasets}
          runs={runs}
          activeRun={activeRun}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          selectedSource={selectedSource}
          selectedScenario={selectedScenario}
          seed={seed}
          onSelectConnector={(src, sc) => {
            setSelectedSource(src);
            setSelectedScenario(sc);
          }}
          onSeedChange={setSeed}
          onSelectRun={(id) => void handleSelectExistingRun(id)}
          onLoadConnector={handleLoadConnector}
          onRunDiscovery={handleRunDiscovery}
          onUploadRun={handleUploadRun}
          streamStatus={streamStatus}
          isStreaming={isStreaming}
          onToggleStream={() => {
            if (!activeRun) return;
            if (isStreaming) {
              stopWsStream();
            } else {
              startWsStream(activeRun.run_id);
            }
          }}
          isBusy={isBusy || isBootstrapping}
          onOpenMobileNav={() => setMobileNavOpen(true)}
        />

        <main className="flex-1 p-4 sm:p-6 space-y-5 max-w-[1600px] w-full mx-auto">
          {/* Active Run Bar */}
          {activeRun && (
            <div className="flex flex-wrap items-center gap-2 text-xs text-[#A1A1A6]">
              <span className="font-mono text-[#EDEDED] font-medium">
                {activeRun.scenario_name}
              </span>
              <span className="rounded-md bg-[#19191B] border border-[#EDEDED]/[0.08] px-2 py-0.5 font-mono text-xs text-[#A1A1A6]">
                {activeRun.dataset_source}
              </span>
              <span className="font-mono text-xs text-[#85858B] tabular-nums">
                {activeRun.run_id} · {activeRun.n_points} pts · {activeRun.n_events} events
              </span>
            </div>
          )}

          {/* Error Banner */}
          {globalError && (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-[#E5484D]/10 border border-[#E5484D]/30 px-4 py-3 text-xs text-[#EDEDED]"
            >
              <div className="flex items-center gap-2.5">
                <AlertCircle className="h-4 w-4 text-[#E5484D] shrink-0" strokeWidth={1.5} aria-hidden="true" />
                <span>{globalError}</span>
              </div>
              <button
                type="button"
                onClick={() => void bootstrapDashboard()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#232325] hover:bg-[#2E2E32] border border-[#EDEDED]/[0.08] px-3 py-1.5 text-xs font-medium text-[#EDEDED] transition-colors duration-150 cursor-pointer"
              >
                <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} aria-hidden="true" />
                <span>Retry connection</span>
              </button>
            </div>
          )}

          {/* 4-Column KPI Strip */}
          {showKpis && (
            <KpiStrip
              telemetry={telemetry}
              graph={graph}
              recommendation={recommendation}
              explanation={explanation}
              targetVar={targetVar}
            />
          )}

          {/* Hero Panel: Live Causal Graph */}
          {showDag && (
            <CausalGraphView
              graph={graph}
              selectedVariable={selectedVariable}
              onSelectVariable={handleSelectGraphVariable}
              mutilatedEdges={simulation?.mutilated_edges_removed ?? []}
              searchQuery={searchQuery}
              isLoading={isBootstrapping || isBusy}
            />
          )}

          {/* Split Row: What-If Intervention Lab & Telemetry Stream */}
          {(showWhatIf || showTelemetry) && (
            <div
              className={`grid gap-5 ${
                showWhatIf && showTelemetry ? "grid-cols-1 xl:grid-cols-12" : "grid-cols-1"
              }`}
            >
              {showWhatIf && (
                <div className={showTelemetry ? "xl:col-span-6" : ""}>
                  <WhatIfLab
                    runId={activeRun?.run_id ?? null}
                    nodes={graph?.nodes ?? []}
                    targetVar={targetVar}
                    selectedVariable={selectedVariable}
                    onSelectVariable={handleSelectGraphVariable}
                    deltaPct={deltaPct}
                    onDeltaPctChange={setDeltaPct}
                    safetyThreshold={safetyThreshold}
                    simulation={simulation}
                    comparison={comparison}
                    isSimulating={isSimulating}
                    error={simError}
                    onSimulate={async (opts) => {
                      if (!activeRun) return;
                      await executeSimulation(
                        activeRun.run_id,
                        opts?.variable ?? selectedVariable,
                        opts?.deltaPct ?? deltaPct,
                        activeRun.target_var,
                        opts?.horizonSteps ?? 30,
                        opts?.nRollouts ?? 100,
                      );
                    }}
                    onRunComparison={handleRunComparison}
                  />
                </div>
              )}

              {showTelemetry && (
                <div className={showWhatIf ? "xl:col-span-6" : ""}>
                  <TelemetryChart
                    telemetry={telemetry}
                    targetVar={targetVar}
                    streamedPoints={streamedPoints}
                    streamedEvents={streamedEvents}
                    isStreaming={isStreaming}
                    streamStatus={streamStatus}
                    onStartReplay={() => {
                      if (activeRun) startWsStream(activeRun.run_id);
                    }}
                    onStopReplay={stopWsStream}
                    selectedVariable={selectedVariable}
                  />
                </div>
              )}
            </div>
          )}

          {/* Minimal Recourse & Refutation Audit */}
          {showRecourse && (
            <RecoursePanel
              recommendation={recommendation}
              explanation={explanation}
              audits={audits}
              safetyThreshold={safetyThreshold}
              onSafetyThresholdChange={(thr) => {
                setSafetyThreshold(thr);
                void handleRefreshAudit(thr);
              }}
              onApplyRecommendation={handleApplyRecommendation}
              onRefreshAudit={() => handleRefreshAudit()}
              isLoading={isAuditing}
              error={recourseError}
              mode={recourseMode}
            />
          )}

          {/* Level 1 vs Level 2 Divergence Chart */}
          {showCorrelation && graph && graph.correlation_vs_intervention.length > 0 && (
            <CorrelationChart
              items={graph.correlation_vs_intervention}
              onSelectVariable={handleSelectGraphVariable}
            />
          )}
        </main>
      </div>
    </div>
  );
}
