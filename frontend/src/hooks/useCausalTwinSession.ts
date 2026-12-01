"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  connectTelemetryStream,
  createBenchmarkRun,
  discoverGraph,
  explainRun,
  getGraph,
  getHealth,
  getTelemetry,
  listAudits,
  listDatasets,
  listRuns,
  loadDatasetRun,
  recommendRecourse,
  simulateIntervention,
  uploadCustomRun,
  type CausalGraphResponse,
  type DatasetInfo,
  type DatasetSource,
  type DiscreteEventRecord,
  type ExplainResponse,
  type HealthResponse,
  type InterventionAuditSchema,
  type RecommendResponse,
  type RunSummary,
  type SimulationResponse,
  type StreamConnectionStatus,
  type TelemetryPoint,
  type TelemetryResponse,
  type UploadRunParams,
} from "@/lib/api";

export const MAX_STREAMED_POINTS = 500;

function pickDefaultInterventionVar(graph: CausalGraphResponse | null): string {
  if (!graph) return "Actuator_X";
  const actuators = graph.nodes
    .filter((n) => n.controllable && n.id !== graph.target_var)
    .sort(
      (a, b) =>
        Math.abs(b.interventional_risk_reduction) - Math.abs(a.interventional_risk_reduction),
    );
  if (actuators.length > 0) return actuators[0].id;
  const fallback = graph.nodes.find((n) => n.id !== graph.target_var);
  return fallback?.id ?? "Actuator_X";
}

function pickRootAndSymptomPair(
  graph: CausalGraphResponse | null,
): { actuator: string; symptom: string } | null {
  if (!graph) return null;
  const actuators = graph.nodes
    .filter((n) => n.controllable && n.id !== graph.target_var)
    .sort(
      (a, b) =>
        Math.abs(b.interventional_risk_reduction) - Math.abs(a.interventional_risk_reduction),
    );
  const nonCtrl = graph.nodes
    .filter((n) => !n.controllable && n.id !== graph.target_var)
    .sort(
      (a, b) =>
        Math.abs(b.observational_correlation) - Math.abs(a.observational_correlation),
    );

  const act = actuators.find((a) => a.id === "Actuator_X")?.id ?? actuators[0]?.id;
  const sym =
    nonCtrl.find((s) => s.id === "Symptom_Z")?.id ??
    nonCtrl.find((s) => s.role === "symptom")?.id ??
    nonCtrl[0]?.id;
  if (!act || !sym) return null;
  return { actuator: act, symptom: sym };
}

function toErrorMessage(err: unknown, fallback: string): string {
  return err instanceof Error ? err.message : fallback;
}

export function useCausalTwinSession() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [activeRun, setActiveRun] = useState<RunSummary | null>(null);

  const [selectedSource, setSelectedSource] = useState<DatasetSource>("synthetic");
  const [selectedScenario, setSelectedScenario] = useState("valve_stiction");
  const [seed, setSeed] = useState(42);
  const [searchQuery, setSearchQuery] = useState("");

  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [graph, setGraph] = useState<CausalGraphResponse | null>(null);
  const [simulation, setSimulation] = useState<SimulationResponse | null>(null);
  const [comparison, setComparison] = useState<{
    actuator: SimulationResponse;
    symptom: SimulationResponse;
  } | null>(null);
  const [recommendation, setRecommendation] = useState<RecommendResponse | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [audits, setAudits] = useState<InterventionAuditSchema[]>([]);

  const [selectedVariable, setSelectedVariable] = useState("Actuator_X");
  const [deltaPct, setDeltaPct] = useState(-30);
  const [safetyThreshold, setSafetyThreshold] = useState(0.2);

  const [isBootstrapping, setIsBootstrapping] = useState(true);
  const [isBusy, setIsBusy] = useState(false);
  const [isSimulating, setIsSimulating] = useState(false);
  const [isAuditing, setIsAuditing] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);
  const [simError, setSimError] = useState<string | null>(null);
  const [recourseError, setRecourseError] = useState<string | null>(null);

  // WebSocket stream state
  const [streamStatus, setStreamStatus] = useState<StreamConnectionStatus>("idle");
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamedPoints, setStreamedPoints] = useState<TelemetryPoint[]>([]);
  const [streamedEvents, setStreamedEvents] = useState<DiscreteEventRecord[]>([]);
  const wsHandleRef = useRef<{ close: () => void } | null>(null);
  const simAbortRef = useRef<AbortController | null>(null);
  const hydrateAbortRef = useRef<AbortController | null>(null);

  const stopWsStream = useCallback(() => {
    wsHandleRef.current?.close();
    wsHandleRef.current = null;
    setIsStreaming(false);
  }, []);

  const startWsStream = useCallback(
    (runId: string) => {
      stopWsStream();
      setStreamedPoints([]);
      setStreamedEvents([]);
      setIsStreaming(true);

      wsHandleRef.current = connectTelemetryStream(runId, {
        intervalMs: 80,
        startIdx: 0,
        stepSize: 2,
        onStatusChange: (status) => {
          setStreamStatus(status);
          if (status === "completed" || status === "error") {
            setIsStreaming(false);
          }
        },
        onFrame: (frame) => {
          setStreamedPoints((prev) => {
            const next = [...prev, { timestamp_s: frame.timestamp_s, values: frame.values }];
            return next.length > MAX_STREAMED_POINTS
              ? next.slice(next.length - MAX_STREAMED_POINTS)
              : next;
          });
          if (frame.events.length > 0) {
            setStreamedEvents((prev) => [
              ...prev,
              ...frame.events.map((ev) => ({
                timestamp_s: ev.timestamp_s,
                event_type: ev.event_type,
                severity: ev.severity,
                metadata: {},
              })),
            ]);
          }
        },
        onComplete: () => {
          setIsStreaming(false);
          setStreamStatus("completed");
        },
        onError: () => {
          setIsStreaming(false);
        },
      });
    },
    [stopWsStream],
  );

  const executeSimulation = useCallback(
    async (
      runId: string,
      variable: string,
      delta: number,
      targetVar: string,
      horizonSteps = 30,
      nRollouts = 100,
    ) => {
      simAbortRef.current?.abort();
      const ctrl = new AbortController();
      simAbortRef.current = ctrl;
      setIsSimulating(true);
      setSimError(null);

      try {
        const res = await simulateIntervention(
          {
            run_id: runId,
            variable,
            delta_pct: delta,
            horizon_steps: horizonSteps,
            n_rollouts: nRollouts,
            target_var: targetVar,
            seed: 42,
          },
          ctrl.signal,
        );
        if (ctrl.signal.aborted) return;
        setSimulation(res);
        const latestAudits = await listAudits(runId, ctrl.signal);
        if (!ctrl.signal.aborted) {
          setAudits(latestAudits);
        }
      } catch (err) {
        if (ctrl.signal.aborted) return;
        setSimError(toErrorMessage(err, "Simulation failed."));
      } finally {
        if (!ctrl.signal.aborted) {
          setIsSimulating(false);
        }
      }
    },
    [],
  );

  const hydrateRun = useCallback(
    async (run: RunSummary, threshold = 0.2) => {
      hydrateAbortRef.current?.abort();
      const ctrl = new AbortController();
      hydrateAbortRef.current = ctrl;

      stopWsStream();
      setStreamedPoints([]);
      setStreamedEvents([]);
      setStreamStatus("idle");
      setComparison(null);
      setSimulation(null);
      setRecommendation(null);
      setExplanation(null);
      setAudits([]);
      setSimError(null);
      setRecourseError(null);
      setGlobalError(null);

      let tel: TelemetryResponse;
      try {
        tel = await getTelemetry(run.run_id, {}, ctrl.signal);
      } catch (err) {
        if (ctrl.signal.aborted) return;
        throw err;
      }
      if (ctrl.signal.aborted) return;
      setTelemetry(tel);

      let loadedGraph: CausalGraphResponse;
      try {
        loadedGraph = await getGraph(run.run_id, ctrl.signal);
      } catch (err) {
        if (ctrl.signal.aborted) return;
        if (err instanceof ApiError && err.status === 404) {
          loadedGraph = await discoverGraph(
            {
              run_id: run.run_id,
              max_lag: 2,
              alpha: 0.05,
              method: "native",
              target_var: run.target_var,
            },
            ctrl.signal,
          );
        } else {
          throw err;
        }
      }
      if (ctrl.signal.aborted) return;
      setGraph(loadedGraph);

      const defaultVar = pickDefaultInterventionVar(loadedGraph);
      setSelectedVariable(defaultVar);
      setDeltaPct(-30);

      // Update each analytical panel progressively as its endpoint finishes
      const simPromise = simulateIntervention(
        {
          run_id: run.run_id,
          variable: defaultVar,
          delta_pct: -30,
          horizon_steps: 30,
          n_rollouts: 100,
          target_var: run.target_var,
          seed: 42,
        },
        ctrl.signal,
      )
        .then((res) => {
          if (!ctrl.signal.aborted) setSimulation(res);
        })
        .catch((err) => {
          if (!ctrl.signal.aborted) {
            setSimError(toErrorMessage(err, "Counterfactual simulation failed."));
          }
        });

      const recPromise = recommendRecourse(
        {
          run_id: run.run_id,
          safety_threshold: threshold,
          horizon_steps: 30,
          n_rollouts: 80,
          target_var: run.target_var,
          seed: 42,
        },
        ctrl.signal,
      )
        .then((res) => {
          if (!ctrl.signal.aborted) setRecommendation(res);
        })
        .catch((err) => {
          if (!ctrl.signal.aborted) {
            const msg = toErrorMessage(err, "Recourse recommendation failed.");
            setRecourseError((prev) => (prev ? `${prev} · ${msg}` : msg));
          }
        });

      setIsAuditing(true);
      const expPromise = explainRun(
        {
          run_id: run.run_id,
          safety_threshold: threshold,
          horizon_steps: 30,
          n_placebo_trials: 3,
          n_sensitivity_trials: 10,
          target_var: run.target_var,
          seed: 42,
        },
        ctrl.signal,
      )
        .then((res) => {
          if (!ctrl.signal.aborted) setExplanation(res);
        })
        .catch((err) => {
          if (!ctrl.signal.aborted) {
            const msg = toErrorMessage(err, "Refutation audit failed.");
            setRecourseError((prev) => (prev ? `${prev} · ${msg}` : msg));
          }
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setIsAuditing(false);
        });

      await Promise.all([simPromise, recPromise, expPromise]);
      if (ctrl.signal.aborted) return;
      const auditList = await listAudits(run.run_id, ctrl.signal).catch((err) => {
        if (!ctrl.signal.aborted) {
          const msg = toErrorMessage(err, "Failed to load audit log.");
          setRecourseError((prev) => (prev ? `${prev} · ${msg}` : msg));
        }
        return [] as InterventionAuditSchema[];
      });
      if (!ctrl.signal.aborted) {
        setAudits(auditList);
      }
    },
    [stopWsStream],
  );

  const bootstrapDashboard = useCallback(async () => {
    setIsBootstrapping(true);
    setGlobalError(null);
    try {
      const [h, ds, runList] = await Promise.all([getHealth(), listDatasets(), listRuns()]);
      setHealth(h);
      setDatasets(ds);

      let availableRuns = runList;
      if (availableRuns.length === 0) {
        const created = await createBenchmarkRun({
          scenario_name: "valve_stiction",
          n_steps: 300,
          seed: 42,
          auto_discover: true,
        });
        availableRuns = [created];
      }
      setRuns(availableRuns);

      const initialRun =
        availableRuns.find((r) => r.run_id === "demo-valve-stiction") ?? availableRuns[0];
      setActiveRun(initialRun);
      if (
        initialRun.dataset_source === "synthetic" ||
        initialRun.dataset_source === "tep" ||
        initialRun.dataset_source === "cmapss" ||
        initialRun.dataset_source === "swat"
      ) {
        setSelectedSource(initialRun.dataset_source);
        setSelectedScenario(initialRun.scenario_name);
      }
      await hydrateRun(initialRun, 0.2);
    } catch (err) {
      setGlobalError(
        err instanceof Error
          ? `${err.message}. Ensure FastAPI is running on localhost:8000.`
          : "Unable to connect to CausalTwin backend API.",
      );
    } finally {
      setIsBootstrapping(false);
    }
  }, [hydrateRun]);

  useEffect(() => {
    let ignore = false;
    async function init() {
      if (!ignore) {
        await bootstrapDashboard();
      }
    }
    void init();
    return () => {
      ignore = true;
      hydrateAbortRef.current?.abort();
      wsHandleRef.current?.close();
      simAbortRef.current?.abort();
    };
  }, [bootstrapDashboard]);

  const handleLoadConnector = async () => {
    setIsBusy(true);
    setGlobalError(null);
    try {
      const run = await loadDatasetRun({
        dataset_source: selectedSource,
        scenario_name: selectedScenario,
        n_steps: 300,
        seed,
        auto_discover: true,
      });
      const updatedRuns = await listRuns();
      setRuns(updatedRuns);
      setActiveRun(run);
      await hydrateRun(run, safetyThreshold);
    } catch (err) {
      setGlobalError(toErrorMessage(err, "Failed to load dataset run."));
    } finally {
      setIsBusy(false);
    }
  };

  const handleSelectExistingRun = async (runId: string) => {
    const found = runs.find((r) => r.run_id === runId);
    if (!found) return;
    setIsBusy(true);
    setGlobalError(null);
    try {
      setActiveRun(found);
      await hydrateRun(found, safetyThreshold);
    } catch (err) {
      setGlobalError(toErrorMessage(err, "Failed to load run."));
    } finally {
      setIsBusy(false);
    }
  };

  const handleRunDiscovery = async () => {
    if (!activeRun) return;
    setIsBusy(true);
    setGlobalError(null);
    try {
      const discovered = await discoverGraph({
        run_id: activeRun.run_id,
        max_lag: 2,
        alpha: 0.05,
        method: "native",
        target_var: activeRun.target_var,
      });
      setGraph(discovered);
      const nextVar = pickDefaultInterventionVar(discovered);
      setSelectedVariable(nextVar);
      await hydrateRun(activeRun, safetyThreshold);
    } catch (err) {
      setGlobalError(toErrorMessage(err, "Causal discovery failed."));
    } finally {
      setIsBusy(false);
    }
  };

  const handleUploadRun = async (params: UploadRunParams): Promise<RunSummary> => {
    setIsBusy(true);
    setGlobalError(null);
    try {
      const uploaded = await uploadCustomRun(params);
      const updatedRuns = await listRuns();
      setRuns(updatedRuns);
      setActiveRun(uploaded);
      await hydrateRun(uploaded, safetyThreshold);
      return uploaded;
    } finally {
      setIsBusy(false);
    }
  };

  const handleSelectGraphVariable = (variable: string) => {
    setSelectedVariable(variable);
    if (activeRun && variable !== activeRun.target_var) {
      void executeSimulation(activeRun.run_id, variable, deltaPct, activeRun.target_var);
    }
  };

  const handleRunComparison = async () => {
    if (!activeRun) return;
    const pair = pickRootAndSymptomPair(graph);
    if (!pair) return;
    setIsSimulating(true);
    setSimError(null);
    try {
      const [actRes, symRes] = await Promise.all([
        simulateIntervention({
          run_id: activeRun.run_id,
          variable: pair.actuator,
          delta_pct: -30,
          horizon_steps: 30,
          n_rollouts: 100,
          target_var: activeRun.target_var,
          seed: 42,
        }),
        simulateIntervention({
          run_id: activeRun.run_id,
          variable: pair.symptom,
          delta_pct: -30,
          horizon_steps: 30,
          n_rollouts: 100,
          target_var: activeRun.target_var,
          seed: 42,
        }),
      ]);
      setSelectedVariable(pair.actuator);
      setDeltaPct(-30);
      setSimulation(actRes);
      setComparison({ actuator: actRes, symptom: symRes });
      const latestAudits = await listAudits(activeRun.run_id);
      setAudits(latestAudits);
    } catch (err) {
      setSimError(toErrorMessage(err, "Comparison simulation failed."));
    } finally {
      setIsSimulating(false);
    }
  };

  const handleRefreshAudit = async (overrideThreshold?: number) => {
    if (!activeRun) return;
    const thr = overrideThreshold ?? safetyThreshold;
    setIsAuditing(true);
    setRecourseError(null);
    try {
      const [recRes, expRes, auditList] = await Promise.all([
        recommendRecourse({
          run_id: activeRun.run_id,
          safety_threshold: thr,
          horizon_steps: 30,
          n_rollouts: 80,
          target_var: activeRun.target_var,
          seed: 42,
        }),
        explainRun({
          run_id: activeRun.run_id,
          safety_threshold: thr,
          horizon_steps: 30,
          n_placebo_trials: 3,
          n_sensitivity_trials: 12,
          target_var: activeRun.target_var,
          seed: 42,
        }),
        listAudits(activeRun.run_id),
      ]);
      setRecommendation(recRes);
      setExplanation(expRes);
      setAudits(auditList);
    } catch (err) {
      setRecourseError(toErrorMessage(err, "Recourse & refutation audit failed."));
    } finally {
      setIsAuditing(false);
    }
  };

  return {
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
  };
}
