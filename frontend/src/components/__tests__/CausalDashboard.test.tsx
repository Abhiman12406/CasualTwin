import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CausalGraphView } from "@/components/CausalGraphView";
import { TelemetryChart } from "@/components/TelemetryChart";
import { WhatIfLab } from "@/components/WhatIfLab";
import { RecoursePanel } from "@/components/RecoursePanel";
import type {
  CausalGraphResponse,
  ExplainResponse,
  RecommendResponse,
  SimulationResponse,
  TelemetryResponse,
} from "@/lib/api";

const MOCK_GRAPH: CausalGraphResponse = {
  graph_id: "graph-1",
  run_id: "demo-valve-stiction",
  method_used: "native",
  target_var: "Failure_Risk",
  is_dag: true,
  created_at: "2026-12-01T00:00:00Z",
  nodes: [
    {
      id: "Actuator_X",
      role: "actuator",
      controllable: true,
      tier: 0,
      unit: "%",
      bounds: [10, 100],
      observational_correlation: 0.74,
      interventional_risk_reduction: 0.54,
    },
    {
      id: "Machine_Temp",
      role: "state",
      controllable: false,
      tier: 1,
      unit: "°C",
      bounds: null,
      observational_correlation: 0.88,
      interventional_risk_reduction: 0.42,
    },
    {
      id: "Symptom_Z",
      role: "symptom",
      controllable: false,
      tier: 2,
      unit: "bar",
      bounds: null,
      observational_correlation: 0.62,
      interventional_risk_reduction: 0.0,
    },
    {
      id: "Failure_Risk",
      role: "failure",
      controllable: false,
      tier: 3,
      unit: "prob",
      bounds: null,
      observational_correlation: 1.0,
      interventional_risk_reduction: 0.0,
    },
  ],
  edges: [
    {
      source: "Actuator_X",
      target: "Machine_Temp",
      lag: 1,
      weight: 0.72,
      p_value: 0.001,
      score: 0.72,
    },
    {
      source: "Machine_Temp",
      target: "Symptom_Z",
      lag: 0,
      weight: 0.61,
      p_value: 0.002,
      score: 0.61,
    },
    {
      source: "Machine_Temp",
      target: "Failure_Risk",
      lag: 0,
      weight: 0.83,
      p_value: 0.0001,
      score: 0.83,
    },
  ],
  correlation_vs_intervention: [
    {
      variable: "Actuator_X",
      observational_correlation: 0.74,
      interventional_risk_reduction: 0.54,
      controllable: true,
    },
    {
      variable: "Symptom_Z",
      observational_correlation: 0.62,
      interventional_risk_reduction: 0.0,
      controllable: false,
    },
  ],
};

const MOCK_SIM: SimulationResponse = {
  audit_id: "audit-1",
  run_id: "demo-valve-stiction",
  variable: "Actuator_X",
  delta_pct: -30,
  current_value: 82.0,
  intervened_value: 57.4,
  target_var: "Failure_Risk",
  horizon_steps: 5,
  n_rollouts: 50,
  baseline_final_risk: 0.83,
  intervened_final_risk: 0.19,
  risk_reduction: 0.64,
  relative_risk_ratio: 0.229,
  e_value: 8.21,
  baseline_trajectory: {
    steps: [1, 2, 3, 4, 5],
    mean: [0.81, 0.82, 0.82, 0.83, 0.83],
    p05: [0.76, 0.77, 0.77, 0.78, 0.78],
    p50: [0.81, 0.82, 0.82, 0.83, 0.83],
    p95: [0.86, 0.87, 0.87, 0.88, 0.88],
    std: [0.02, 0.02, 0.02, 0.02, 0.02],
  },
  intervened_trajectory: {
    steps: [1, 2, 3, 4, 5],
    mean: [0.65, 0.48, 0.34, 0.24, 0.19],
    p05: [0.58, 0.41, 0.28, 0.19, 0.14],
    p50: [0.65, 0.48, 0.34, 0.24, 0.19],
    p95: [0.72, 0.55, 0.41, 0.3, 0.24],
    std: [0.04, 0.04, 0.04, 0.03, 0.03],
  },
  all_baseline: {},
  all_intervened: {},
  mutilated_edges_removed: [["Machine_Temp", "Symptom_Z"]],
};

const MOCK_REC: RecommendResponse = {
  run_id: "demo-valve-stiction",
  feasible: true,
  variable: "Actuator_X",
  interventions: { Actuator_X: 55.8 },
  delta_pct: -32,
  delta_abs: -26.2,
  current_value: 82.0,
  target_value: 55.8,
  baseline_risk: 0.83,
  predicted_risk: 0.185,
  risk_reduction: 0.645,
  safety_threshold: 0.2,
  evaluated_candidates: [
    {
      variable: "Actuator_X",
      delta_pct: -32,
      current_value: 82.0,
      target_value: 55.8,
      predicted_risk: 0.185,
      risk_reduction: 0.645,
      feasible: true,
    },
  ],
};

const MOCK_EXPLAIN: ExplainResponse = {
  run_id: "demo-valve-stiction",
  summary: "Actuator_X drives Machine_Temp which raises Failure_Risk.",
  root_cause_variable: "Actuator_X",
  target_var: "Failure_Risk",
  causal_paths: [["Actuator_X", "Machine_Temp", "Failure_Risk"]],
  spurious_correlates: [
    {
      variable: "Symptom_Z",
      observational_correlation: 0.62,
      interventional_risk_reduction: 0.0,
    },
  ],
  baseline_risk: 0.83,
  intervened_risk: 0.185,
  risk_reduction: 0.645,
  placebo_effect: 0.0,
  placebo_passed: true,
  confounder_sensitivity_score: 0.89,
  confounder_mean_effect: 0.62,
  confounder_std_effect: 0.04,
  confounder_passed: true,
  risk_ratio: 0.223,
  e_value: 8.45,
  all_checks_passed: true,
};

describe("CausalTwin UI Components", () => {
  it("selects intervention target when clicking a node in CausalGraphView", () => {
    const onSelect = vi.fn();
    render(
      <CausalGraphView
        graph={MOCK_GRAPH}
        selectedVariable="Actuator_X"
        onSelectVariable={onSelect}
        mutilatedEdges={[["Machine_Temp", "Symptom_Z"]]}
      />,
    );

    const symptomBtn = screen.getByRole("button", { name: /Select node Symptom_Z/i });
    fireEvent.click(symptomBtn);
    expect(onSelect).toHaveBeenCalledWith("Symptom_Z");
    expect(screen.getByText(/Severed by do\(Actuator_X\)/i)).toBeInTheDocument();
  });

  it("renders WhatIfLab metrics, graphical surgery pill, and triggers simulation", () => {
    const onSimulate = vi.fn().mockResolvedValue(undefined);
    const onCompare = vi.fn().mockResolvedValue(undefined);
    render(
      <WhatIfLab
        runId="demo-valve-stiction"
        nodes={MOCK_GRAPH.nodes}
        targetVar="Failure_Risk"
        selectedVariable="Actuator_X"
        onSelectVariable={vi.fn()}
        deltaPct={-30}
        onDeltaPctChange={vi.fn()}
        safetyThreshold={0.2}
        simulation={MOCK_SIM}
        comparison={null}
        isSimulating={false}
        error={null}
        onSimulate={onSimulate}
        onRunComparison={onCompare}
      />,
    );

    expect(screen.getByText(/83\.0%/)).toBeInTheDocument();
    expect(screen.getByText(/19\.0%/)).toBeInTheDocument();
    expect(screen.getByText(/8\.21/)).toBeInTheDocument();
    expect(screen.getByText(/Machine_Temp → Symptom_Z/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Simulate/i }));
    expect(onSimulate).toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: /Compare Root Cause vs Symptom/i }));
    expect(onCompare).toHaveBeenCalled();
  });

  it("renders RecoursePanel recommendations, refutations, and applies recourse", () => {
    const onApply = vi.fn();
    render(
      <RecoursePanel
        recommendation={MOCK_REC}
        explanation={MOCK_EXPLAIN}
        audits={[]}
        safetyThreshold={0.2}
        onSafetyThresholdChange={vi.fn()}
        onApplyRecommendation={onApply}
        onRefreshAudit={vi.fn().mockResolvedValue(undefined)}
        isLoading={false}
      />,
    );

    expect(screen.getByText(/FEASIBLE RECOURSE/i)).toBeInTheDocument();
    expect(screen.getByText(/All Refutations Passed/i)).toBeInTheDocument();
    expect(screen.getByText(/8\.45/)).toBeInTheDocument();
    expect(screen.getByText(/0\.0000/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Test in Lab/i }));
    expect(onApply).toHaveBeenCalledWith("Actuator_X", -32);
  });

  it("renders TelemetryChart with telemetry points, discrete events, and replay trigger", () => {
    const mockTelemetry: TelemetryResponse = {
      run_id: "demo-valve-stiction",
      channels: ["Actuator_X", "Machine_Temp", "Failure_Risk"],
      node_metadata: {
        Actuator_X: {
          name: "Actuator_X",
          role: "actuator",
          controllable: true,
          tier: 0,
          unit: "%",
          bounds: [10, 100],
        },
        Machine_Temp: {
          name: "Machine_Temp",
          role: "state",
          controllable: false,
          tier: 1,
          unit: "°C",
          bounds: null,
        },
        Failure_Risk: {
          name: "Failure_Risk",
          role: "failure",
          controllable: false,
          tier: 3,
          unit: "prob",
          bounds: null,
        },
      },
      points: [
        { timestamp_s: 0, values: { Actuator_X: 45, Machine_Temp: 62, Failure_Risk: 0.08 } },
        { timestamp_s: 1, values: { Actuator_X: 78, Machine_Temp: 84, Failure_Risk: 0.81 } },
      ],
      events: [{ timestamp_s: 1, event_type: "valve_trip", severity: 0.9, metadata: {} }],
      total_points: 2,
    };
    const onReplay = vi.fn();

    render(
      <TelemetryChart
        telemetry={mockTelemetry}
        targetVar="Failure_Risk"
        streamedPoints={[]}
        streamedEvents={[]}
        isStreaming={false}
        streamStatus="idle"
        onStartReplay={onReplay}
        onStopReplay={vi.fn()}
        selectedVariable="Actuator_X"
      />,
    );

    expect(screen.getByText(/2\/2 pts/i)).toBeInTheDocument();
    expect(screen.getByText(/valve_trip @ 1s/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Replay WS/i }));
    expect(onReplay).toHaveBeenCalled();
  });

  it("renders RecoursePanel error alert instead of generic fallback text", () => {
    render(
      <RecoursePanel
        recommendation={null}
        explanation={null}
        audits={[]}
        safetyThreshold={0.2}
        onSafetyThresholdChange={vi.fn()}
        onApplyRecommendation={vi.fn()}
        onRefreshAudit={vi.fn().mockResolvedValue(undefined)}
        isLoading={false}
        error="Recourse optimization timed out"
      />,
    );

    expect(screen.getByRole("alert")).toHaveTextContent("Recourse optimization timed out");
    expect(
      screen.queryByText(/Run discovery to compute minimal controllable recourse/i),
    ).not.toBeInTheDocument();
  });

  it("triggers simulation on pointerUp of WhatIfLab delta slider", () => {
    const onSimulate = vi.fn().mockResolvedValue(undefined);
    render(
      <WhatIfLab
        runId="demo-valve-stiction"
        nodes={MOCK_GRAPH.nodes}
        targetVar="Failure_Risk"
        selectedVariable="Actuator_X"
        onSelectVariable={vi.fn()}
        deltaPct={-30}
        onDeltaPctChange={vi.fn()}
        safetyThreshold={0.2}
        simulation={MOCK_SIM}
        comparison={null}
        isSimulating={false}
        error={null}
        onSimulate={onSimulate}
        onRunComparison={vi.fn().mockResolvedValue(undefined)}
      />,
    );

    const slider = screen.getByLabelText(/Intervention Shift/i);
    fireEvent.pointerUp(slider);
    expect(onSimulate).toHaveBeenCalledWith({
      variable: "Actuator_X",
      deltaPct: -30,
      horizonSteps: 30,
      nRollouts: 100,
    });
  });
});
