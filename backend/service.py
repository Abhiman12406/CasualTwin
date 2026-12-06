"""Orchestration service connecting FastAPI routers to causaltwin engine and persistence."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import networkx as nx
import numpy as np
import pandas as pd

from backend.db import DatabaseManager
from backend.schemas import (
    BenchmarkRunCreateRequest,
    CausalGraphResponse,
    CorrelationVsInterventionSchema,
    DatasetInfo,
    DatasetLoadRequest,
    DiscoveryRequest,
    DiscreteEventRecord,
    ExplainRequest,
    ExplainResponse,
    GraphEdgeSchema,
    GraphNodeSchema,
    InterventionAuditSchema,
    InterventionRequest,
    NodeMetadataSchema,
    RecommendRequest,
    RecommendResponse,
    RecourseCandidateSchema,
    RunSummary,
    SimulationResponse,
    SpuriousCorrelateSchema,
    TelemetryPoint,
    TelemetryResponse,
    TrajectorySeriesSchema,
)
from causaltwin.benchmark_data import NodeMetadata
from causaltwin.datasets import (
    LoadedDataset,
    get_dataset_catalog,
    load_custom_csv,
    load_custom_json,
    load_dataset,
)
from causaltwin.discovery import (
    DiscoveredEdge,
    DiscoveryConfig,
    DiscoveryResult,
    discover_causal_dag,
)
from causaltwin.explanation import ExplanationConfig, compute_e_value, explain_and_refute
from causaltwin.ingestion import IngestedStream, IngestionConfig, synchronize_dual_stream
from causaltwin.recommender import RecourseConfig, recommend_minimal_recourse
from causaltwin.scm import SCMConfig, StructuralCausalModel
from causaltwin.simulator import SimulationConfig, TrajectoryStats, WhatIfSimulator


class RunNotFoundError(Exception):
    """Raised when a requested run_id does not exist."""


class GraphNotFoundError(Exception):
    """Raised when no discovered causal graph exists for a run_id."""


class InvalidRequestError(Exception):
    """Raised when request inputs fail domain validation."""


@dataclass
class _RunArtifacts:
    """In-memory cached engine objects for low-latency interactive queries."""

    run_id: str
    dataset_source: str
    scenario_name: str
    target_var: str
    telemetry: pd.DataFrame
    events: pd.DataFrame
    stream: IngestedStream
    node_metadata: dict[str, NodeMetadata]
    discovery: DiscoveryResult | None = None
    scm: StructuralCausalModel | None = None
    graph_response: CausalGraphResponse | None = None


def _to_node_schema(meta: NodeMetadata) -> NodeMetadataSchema:
    return NodeMetadataSchema(
        name=meta.name,
        role=meta.role,
        controllable=meta.controllable,
        tier=meta.tier,
        unit=meta.unit,
        bounds=meta.bounds,
    )


def _to_trajectory_schema(stats: TrajectoryStats) -> TrajectorySeriesSchema:
    steps = list(range(1, len(stats.mean) + 1))
    return TrajectorySeriesSchema(
        steps=steps,
        mean=[float(x) for x in stats.mean],
        p05=[float(x) for x in stats.p05],
        p50=[float(x) for x in stats.p50],
        p95=[float(x) for x in stats.p95],
        std=[float(x) for x in stats.std],
    )


def _compute_probe_reduction(
    simulator: WhatIfSimulator,
    history: pd.DataFrame,
    variable: str,
    sim_cfg: SimulationConfig,
    precomputed_baseline: Any | None = None,
) -> float:
    """Compute signed interventional risk reduction at +/-30% choosing larger magnitude effect."""
    res_neg = simulator.simulate_delta(
        history,
        variable=variable,
        delta_pct=-30.0,
        config=sim_cfg,
        precomputed_baseline=precomputed_baseline,
    )
    res_pos = simulator.simulate_delta(
        history,
        variable=variable,
        delta_pct=30.0,
        config=sim_cfg,
        precomputed_baseline=precomputed_baseline,
    )
    if abs(res_neg.risk_reduction) >= abs(res_pos.risk_reduction):
        return float(res_neg.risk_reduction)
    return float(res_pos.risk_reduction)


class CausalTwinService:
    """Stateful service layer orchestrating DuckDB/SQLite persistence and CausalTwin AI."""

    def __init__(
        self,
        db: DatabaseManager,
        allowed_dataset_dir: str | Path = Path("data/datasets"),
    ) -> None:
        self.db = db
        self.allowed_dataset_dir = Path(allowed_dataset_dir).resolve()
        self._lock = threading.RLock()
        self._cache: dict[str, _RunArtifacts] = {}

    def list_datasets(self) -> list[DatasetInfo]:
        """Return catalog metadata for all built-in dataset connectors."""
        catalog = get_dataset_catalog()
        return [
            DatasetInfo(
                dataset_id=item["dataset_id"],
                name=item["name"],
                description=item["description"],
                default_scenario=item["default_scenario"],
                scenarios=item["scenarios"],
                target_var=item["target_var"],
                channels=[_to_node_schema(m) for m in item["channels"]],
                available_locally=item["available_locally"],
            )
            for item in catalog
        ]

    def _persist_loaded_dataset(
        self,
        loaded: LoadedDataset,
        seed: int | None,
        run_id: str | None = None,
        auto_discover: bool = False,
    ) -> RunSummary:
        rid = run_id or f"run-{uuid4().hex[:12]}"
        self.db.create_run(
            run_id=rid,
            dataset_source=loaded.dataset_source,
            scenario_name=loaded.scenario_name,
            seed=seed,
            status="created",
            target_var=loaded.target_var,
            node_metadata=loaded.node_metadata,
        )
        self.db.insert_telemetry(
            run_id=rid,
            telemetry=loaded.telemetry,
            node_metadata=loaded.node_metadata,
        )
        self.db.insert_events(run_id=rid, events=loaded.events)

        stream = synchronize_dual_stream(
            telemetry=loaded.telemetry,
            events=loaded.events,
            config=IngestionConfig(dt_seconds=1.0, event_half_life_seconds=5.0),
        )
        with self._lock:
            self._cache[rid] = _RunArtifacts(
                run_id=rid,
                dataset_source=loaded.dataset_source,
                scenario_name=loaded.scenario_name,
                target_var=loaded.target_var,
                telemetry=loaded.telemetry,
                events=loaded.events,
                stream=stream,
                node_metadata=loaded.node_metadata,
            )

        if auto_discover:
            self.discover_graph(
                DiscoveryRequest(
                    run_id=rid,
                    max_lag=2,
                    alpha=0.05,
                    method="native",
                    target_var=loaded.target_var,
                )
            )

        return self.get_run(rid)

    def create_benchmark_run(
        self,
        req: BenchmarkRunCreateRequest,
        run_id: str | None = None,
    ) -> RunSummary:
        """Generate a deterministic synthetic benchmark run and persist it."""
        loaded = load_dataset(
            dataset_source="synthetic",
            scenario_name=req.scenario_name,
            n_steps=req.n_steps,
            seed=req.seed,
        )
        if req.dt_seconds != 1.0:
            loaded.telemetry["timestamp"] = (
                np.arange(len(loaded.telemetry), dtype=float) * req.dt_seconds
            )
            if not loaded.events.empty:
                loaded.events["timestamp"] = loaded.events["timestamp"] * req.dt_seconds
        return self._persist_loaded_dataset(
            loaded=loaded,
            seed=req.seed,
            run_id=run_id,
            auto_discover=req.auto_discover,
        )

    def load_dataset_run(self, req: DatasetLoadRequest) -> RunSummary:
        """Load a built-in dataset connector (synthetic/tep/cmapss/swat) into persistence."""
        resolved_fixture: Path | None = None
        if req.fixture_path is not None:
            raw_path = Path(req.fixture_path)
            if raw_path.is_absolute():
                raise InvalidRequestError(
                    "fixture_path must be a relative path inside the datasets directory."
                )
            candidate = (self.allowed_dataset_dir / raw_path).resolve()
            if not candidate.is_relative_to(self.allowed_dataset_dir):
                raise InvalidRequestError("fixture_path escapes the allowed datasets directory.")
            resolved_fixture = candidate

        try:
            loaded = load_dataset(
                dataset_source=req.dataset_source,
                scenario_name=req.scenario_name,
                n_steps=req.n_steps,
                seed=req.seed,
                fixture_path=resolved_fixture,
            )
        except (ValueError, FileNotFoundError) as exc:
            raise InvalidRequestError(str(exc)) from exc

        return self._persist_loaded_dataset(
            loaded=loaded,
            seed=req.seed,
            auto_discover=req.auto_discover,
        )

    def upload_custom_run(
        self,
        filename: str,
        raw_bytes: bytes,
        scenario_name: str = "custom_upload",
        target_var: str = "Failure_Risk",
        timestamp_col: str = "timestamp",
        column_roles: dict[str, str] | None = None,
    ) -> RunSummary:
        """Parse an uploaded CSV or JSON telemetry payload and persist it."""
        if not raw_bytes:
            raise InvalidRequestError("Uploaded file is empty.")
        lower_name = filename.lower()
        try:
            if lower_name.endswith(".json"):
                loaded = load_custom_json(
                    raw_bytes=raw_bytes,
                    scenario_name=scenario_name,
                    target_var=target_var,
                    timestamp_col=timestamp_col,
                    column_roles=column_roles,
                )
            else:
                loaded = load_custom_csv(
                    source=raw_bytes,
                    scenario_name=scenario_name,
                    target_var=target_var,
                    timestamp_col=timestamp_col,
                    column_roles=column_roles,
                )
        except Exception as exc:
            safe_name = Path(filename).name
            raise InvalidRequestError(
                f"Failed to parse uploaded file '{safe_name}'. "
                "Ensure it is valid CSV or JSON telemetry."
            ) from exc

        return self._persist_loaded_dataset(loaded=loaded, seed=None, auto_discover=False)

    def list_runs(self) -> list[RunSummary]:
        """Return metadata summaries for all persisted runs."""
        rows = self.db.list_runs()
        counts = self.db.count_all_run_records()
        summaries: list[RunSummary] = []
        for row in rows:
            n_points, n_events = counts.get(row["run_id"], (0, 0))
            summaries.append(
                RunSummary(
                    run_id=row["run_id"],
                    dataset_source=row["dataset_source"],
                    scenario_name=row["scenario_name"],
                    seed=row["seed"],
                    status=row["status"],
                    created_at=row["created_at"],
                    target_var=row["target_var"],
                    n_points=n_points,
                    n_events=n_events,
                    channels=[_to_node_schema(m) for m in row["node_metadata"].values()],
                )
            )
        return summaries

    def get_run(self, run_id: str) -> RunSummary:
        """Fetch metadata summary for a single persisted run."""
        row = self.db.get_run(run_id)
        if row is None:
            raise RunNotFoundError(f"Run '{run_id}' not found.")
        n_points, n_events = self.db.count_run_records(run_id)
        return RunSummary(
            run_id=row["run_id"],
            dataset_source=row["dataset_source"],
            scenario_name=row["scenario_name"],
            seed=row["seed"],
            status=row["status"],
            created_at=row["created_at"],
            target_var=row["target_var"],
            n_points=n_points,
            n_events=n_events,
            channels=[_to_node_schema(m) for m in row["node_metadata"].values()],
        )

    def _load_artifacts(self, run_id: str) -> _RunArtifacts:
        """Return cached run artifacts, or hydrate cleanly from DuckDB + SQLite."""
        with self._lock:
            cached = self._cache.get(run_id)
            if cached is not None:
                return cached

        run_row = self.db.get_run(run_id)
        if run_row is None:
            raise RunNotFoundError(f"Run '{run_id}' not found.")

        telemetry = self.db.query_telemetry(run_id=run_id)
        if telemetry.empty:
            raise InvalidRequestError(f"Run '{run_id}' has no persisted telemetry points.")
        events = self.db.query_events(run_id=run_id)
        node_metadata: dict[str, NodeMetadata] = run_row["node_metadata"]
        target_var = run_row["target_var"]

        stream = synchronize_dual_stream(
            telemetry=telemetry,
            events=events,
            config=IngestionConfig(dt_seconds=1.0, event_half_life_seconds=5.0),
        )

        discovery_res: DiscoveryResult | None = None
        scm: StructuralCausalModel | None = None
        graph_resp: CausalGraphResponse | None = None

        graph_row = self.db.get_latest_causal_graph(run_id)
        if graph_row is not None:
            dag = nx.DiGraph()
            for node in graph_row["nodes"]:
                dag.add_node(
                    node["id"],
                    role=node.get("role", "state"),
                    controllable=bool(node.get("controllable", False)),
                    tier=int(node.get("tier", 1)),
                )
            discovered_edges: list[DiscoveredEdge] = []
            for edge in graph_row["edges"]:
                dag.add_edge(
                    edge["source"],
                    edge["target"],
                    lag=int(edge.get("lag", 0)),
                    weight=float(edge.get("weight", 0.0)),
                    p_value=float(edge.get("p_value", 0.05)),
                )
                discovered_edges.append(
                    DiscoveredEdge(
                        source=edge["source"],
                        target=edge["target"],
                        lag=int(edge.get("lag", 0)),
                        weight=float(edge.get("weight", 0.0)),
                        p_value=float(edge.get("p_value", 0.05)),
                        score=float(edge.get("score", abs(edge.get("weight", 0.0)))),
                    )
                )
            if nx.is_directed_acyclic_graph(dag):
                vars_list = [n for n in dag.nodes if n in stream.data.columns]
                adj = pd.DataFrame(0.0, index=vars_list, columns=vars_list, dtype=float)
                for e in discovered_edges:
                    if e.source in adj.index and e.target in adj.columns:
                        adj.loc[e.source, e.target] = e.weight

                metrics = graph_row["metrics"]
                discovery_res = DiscoveryResult(
                    dag=dag,
                    edges=discovered_edges,
                    method_used=str(metrics.get("method_used", "native")),
                    adjacency_matrix=adj,
                    correlation_with_target={
                        n["id"]: float(n.get("observational_correlation", 0.0))
                        for n in graph_row["nodes"]
                    },
                )
                scm = StructuralCausalModel.fit(
                    data=stream.data,
                    dag=dag,
                    node_metadata=node_metadata,
                )
                graph_resp = self._build_graph_response_from_row(graph_row)

        artifacts = _RunArtifacts(
            run_id=run_id,
            dataset_source=run_row["dataset_source"],
            scenario_name=run_row["scenario_name"],
            target_var=target_var,
            telemetry=telemetry,
            events=events,
            stream=stream,
            node_metadata=node_metadata,
            discovery=discovery_res,
            scm=scm,
            graph_response=graph_resp,
        )
        with self._lock:
            self._cache[run_id] = artifacts
        return artifacts

    @staticmethod
    def _build_graph_response_from_row(graph_row: dict[str, Any]) -> CausalGraphResponse:
        metrics = graph_row["metrics"]
        return CausalGraphResponse(
            graph_id=graph_row["graph_id"],
            run_id=graph_row["run_id"],
            method_used=str(metrics.get("method_used", "native")),
            target_var=str(metrics.get("target_var", "Failure_Risk")),
            is_dag=bool(metrics.get("is_dag", True)),
            nodes=[GraphNodeSchema(**n) for n in graph_row["nodes"]],
            edges=[GraphEdgeSchema(**e) for e in graph_row["edges"]],
            correlation_vs_intervention=[
                CorrelationVsInterventionSchema(**c)
                for c in metrics.get("correlation_vs_intervention", [])
            ],
            created_at=graph_row["created_at"],
        )

    def get_telemetry(
        self,
        run_id: str,
        start_s: float | None = None,
        end_s: float | None = None,
        channels: list[str] | None = None,
        limit: int | None = None,
    ) -> TelemetryResponse:
        """Query windowed telemetry and discrete events for ``run_id`` from DuckDB."""
        run_row = self.db.get_run(run_id)
        if run_row is None:
            raise RunNotFoundError(f"Run '{run_id}' not found.")

        tel_df = self.db.query_telemetry(
            run_id=run_id,
            start_s=start_s,
            end_s=end_s,
            channels=channels,
            limit=limit,
        )
        ev_df = self.db.query_events(run_id=run_id, start_s=start_s, end_s=end_s)

        ch_list = [c for c in tel_df.columns if c != "timestamp"]
        points: list[TelemetryPoint] = []
        if not tel_df.empty:
            ts_vals = tel_df["timestamp"].to_numpy(dtype=float)
            val_cols = {c: tel_df[c].to_numpy(dtype=float) for c in ch_list}
            for idx, ts in enumerate(ts_vals):
                points.append(
                    TelemetryPoint(
                        timestamp_s=float(ts),
                        values={c: float(val_cols[c][idx]) for c in ch_list},
                    )
                )

        events: list[DiscreteEventRecord] = []
        if not ev_df.empty:
            for _, row in ev_df.iterrows():
                events.append(
                    DiscreteEventRecord(
                        timestamp_s=float(row["timestamp"]),
                        event_type=str(row["event_type"]),
                        severity=float(row["severity"]),
                        metadata={},
                    )
                )

        node_meta_schemas = {
            name: _to_node_schema(meta) for name, meta in run_row["node_metadata"].items()
        }
        return TelemetryResponse(
            run_id=run_id,
            channels=ch_list,
            node_metadata=node_meta_schemas,
            points=points,
            events=events,
            total_points=len(points),
        )

    def discover_graph(self, req: DiscoveryRequest) -> CausalGraphResponse:
        """Discover dynamic causal DAG, fit SCM, evaluate Level 1 vs Level 2 metrics, and save."""
        artifacts = self._load_artifacts(req.run_id)
        target_var = req.target_var or artifacts.target_var
        if target_var not in artifacts.stream.data.columns:
            raise InvalidRequestError(f"Target variable '{target_var}' not found in telemetry.")

        discovery = discover_causal_dag(
            data=artifacts.stream.data,
            node_metadata=artifacts.node_metadata,
            target_var=target_var,
            config=DiscoveryConfig(
                max_lag=req.max_lag,
                alpha=req.alpha,
                min_abs_corr=req.min_abs_corr,
                method=req.method,
            ),
        )
        scm_backend = "neural" if len(discovery.dag.nodes) <= 15 else "native"
        scm = StructuralCausalModel.fit(
            data=artifacts.stream.data,
            dag=discovery.dag,
            node_metadata=artifacts.node_metadata,
            config=SCMConfig(backend=scm_backend),
        )

        history = artifacts.stream.data.tail(10)
        simulator = WhatIfSimulator(scm)
        non_target_vars = [v for v in scm.variables if v != target_var]
        is_large_graph = len(non_target_vars) > 15
        probe_cfg = SimulationConfig(
            horizon_steps=30,
            n_rollouts=25 if is_large_graph else 50,
            target_var=target_var,
            seed=42,
        )

        # Evaluate Level 1 correlation vs. Level 2 interventional risk reduction
        if is_large_graph:
            # Prioritize controllable actuators and top-correlated nodes for large graphs
            ranked = sorted(
                non_target_vars,
                key=lambda v: (
                    not (
                        artifacts.node_metadata.get(v) is not None
                        and artifacts.node_metadata[v].controllable
                    ),
                    -abs(discovery.correlation_with_target.get(v, 0.0)),
                ),
            )
            probe_vars = ranked[:15]
        else:
            probe_vars = non_target_vars

        baseline = simulator.prepare_baseline(history, probe_cfg) if probe_vars else None
        int_reductions: dict[str, float] = {}
        for var in probe_vars:
            int_reductions[var] = _compute_probe_reduction(
                simulator,
                history,
                var,
                probe_cfg,
                precomputed_baseline=baseline,
            )

        nodes_payload: list[dict[str, Any]] = []
        for var in scm.variables:
            meta = artifacts.node_metadata.get(var)
            nodes_payload.append(
                {
                    "id": var,
                    "role": meta.role if meta else "state",
                    "controllable": meta.controllable if meta else False,
                    "tier": meta.tier if meta else 1,
                    "unit": meta.unit if meta else "",
                    "bounds": list(meta.bounds) if meta and meta.bounds is not None else None,
                    "observational_correlation": float(
                        discovery.correlation_with_target.get(var, 0.0)
                    ),
                    "interventional_risk_reduction": float(int_reductions.get(var, 0.0)),
                }
            )

        edges_payload = [
            {
                "source": e.source,
                "target": e.target,
                "lag": int(e.lag),
                "weight": float(e.weight),
                "p_value": float(e.p_value),
                "score": float(e.score),
            }
            for e in discovery.edges
        ]

        cvi_payload = [
            {
                "variable": var,
                "observational_correlation": float(discovery.correlation_with_target.get(var, 0.0)),
                "interventional_risk_reduction": float(int_reductions[var]),
                "controllable": bool(
                    artifacts.node_metadata[var].controllable
                    if var in artifacts.node_metadata
                    else False
                ),
            }
            for var in probe_vars
        ]

        metrics_payload = {
            "method_used": discovery.method_used,
            "target_var": target_var,
            "is_dag": nx.is_directed_acyclic_graph(discovery.dag),
            "correlation_vs_intervention": cvi_payload,
        }
        graph_id = self.db.save_causal_graph(
            run_id=req.run_id,
            nodes=nodes_payload,
            edges=edges_payload,
            metrics=metrics_payload,
        )
        self.db.update_run_status(run_id=req.run_id, status="discovered")

        saved_row = self.db.get_latest_causal_graph(req.run_id)
        if saved_row is None:
            raise RuntimeError(f"Failed to retrieve saved causal graph '{graph_id}'.")

        graph_resp = self._build_graph_response_from_row(saved_row)
        with self._lock:
            artifacts.target_var = target_var
            artifacts.discovery = discovery
            artifacts.scm = scm
            artifacts.graph_response = graph_resp
        return graph_resp

    def get_graph(self, run_id: str) -> CausalGraphResponse:
        """Return the latest persisted causal graph for ``run_id``."""
        run_row = self.db.get_run(run_id)
        if run_row is None:
            raise RunNotFoundError(f"Run '{run_id}' not found.")

        with self._lock:
            cached = self._cache.get(run_id)
            if cached is not None and cached.graph_response is not None:
                return cached.graph_response

        graph_row = self.db.get_latest_causal_graph(run_id)
        if graph_row is None:
            raise GraphNotFoundError(
                f"No causal graph discovered yet for run '{run_id}'. Call POST /api/discover first."
            )
        return self._build_graph_response_from_row(graph_row)

    def _ensure_scm(self, run_id: str, target_var: str | None = None) -> _RunArtifacts:
        """Ensure artifacts have a fitted SCM, auto-discovering if needed."""
        artifacts = self._load_artifacts(run_id)
        if artifacts.scm is None or (target_var and target_var != artifacts.target_var):
            self.discover_graph(
                DiscoveryRequest(
                    run_id=run_id,
                    target_var=target_var or artifacts.target_var,
                    method="native",
                )
            )
            artifacts = self._load_artifacts(run_id)
        return artifacts

    def simulate_intervention(self, req: InterventionRequest) -> SimulationResponse:
        """Execute Pearl do-calculus Monte Carlo what-if simulation and log audit record."""
        artifacts = self._ensure_scm(req.run_id, target_var=req.target_var)
        scm = artifacts.scm
        if scm is None:
            raise RuntimeError("SCM initialization unexpectedly failed.")

        target_var = req.target_var or artifacts.target_var
        if req.variable not in scm.equations:
            raise InvalidRequestError(f"Variable '{req.variable}' is not in the discovered SCM.")
        if target_var not in scm.equations:
            raise InvalidRequestError(f"Target variable '{target_var}' is not in the SCM.")

        history = artifacts.stream.data.tail(10)
        buffers = scm.normalize_history(history)
        current_val = float(buffers[req.variable][-1])

        simulator = WhatIfSimulator(scm)
        sim_cfg = SimulationConfig(
            horizon_steps=req.horizon_steps,
            n_rollouts=req.n_rollouts,
            target_var=target_var,
            seed=req.seed,
        )
        sim_res = simulator.simulate_delta(
            history=history,
            variable=req.variable,
            delta_pct=req.delta_pct,
            config=sim_cfg,
        )
        intervened_val = float(sim_res.interventions[req.variable])
        _, e_val = compute_e_value(sim_res.baseline_final_risk, sim_res.intervened_final_risk)

        mutilated_removed = sorted((u, v) for u, v in scm.dag.in_edges(req.variable))
        audit_id = self.db.log_intervention_audit(
            run_id=req.run_id,
            variable=req.variable,
            delta_pct=req.delta_pct,
            baseline_risk=sim_res.baseline_final_risk,
            predicted_risk=sim_res.intervened_final_risk,
            e_value=e_val,
        )
        self.db.update_run_status(run_id=req.run_id, status="ready")

        return SimulationResponse(
            audit_id=audit_id,
            run_id=req.run_id,
            variable=req.variable,
            delta_pct=req.delta_pct,
            current_value=current_val,
            intervened_value=intervened_val,
            target_var=target_var,
            horizon_steps=req.horizon_steps,
            n_rollouts=req.n_rollouts,
            baseline_final_risk=sim_res.baseline_final_risk,
            intervened_final_risk=sim_res.intervened_final_risk,
            risk_reduction=sim_res.risk_reduction,
            relative_risk_ratio=sim_res.relative_risk_ratio,
            e_value=e_val,
            baseline_trajectory=_to_trajectory_schema(sim_res.baseline[target_var]),
            intervened_trajectory=_to_trajectory_schema(sim_res.intervened[target_var]),
            all_baseline={v: _to_trajectory_schema(s) for v, s in sim_res.baseline.items()},
            all_intervened={v: _to_trajectory_schema(s) for v, s in sim_res.intervened.items()},
            mutilated_edges_removed=mutilated_removed,
        )

    def recommend_recourse(self, req: RecommendRequest) -> RecommendResponse:
        """Compute minimal actionable recourse over controllable actuators."""
        artifacts = self._ensure_scm(req.run_id, target_var=req.target_var)
        scm = artifacts.scm
        if scm is None:
            raise RuntimeError("SCM initialization unexpectedly failed.")

        target_var = req.target_var or artifacts.target_var
        history = artifacts.stream.data.tail(10)
        try:
            rec = recommend_minimal_recourse(
                scm=scm,
                history=history,
                node_metadata=artifacts.node_metadata,
                config=RecourseConfig(
                    target_var=target_var,
                    safety_threshold=req.safety_threshold,
                    horizon_steps=req.horizon_steps,
                    n_rollouts=req.n_rollouts,
                    seed=req.seed,
                ),
            )
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc

        return RecommendResponse(
            run_id=req.run_id,
            feasible=rec.feasible,
            variable=rec.variable,
            interventions=rec.interventions,
            delta_pct=rec.delta_pct,
            delta_abs=rec.delta_abs,
            current_value=rec.current_value,
            target_value=rec.target_value,
            baseline_risk=rec.baseline_risk,
            predicted_risk=rec.predicted_risk,
            risk_reduction=rec.risk_reduction,
            safety_threshold=rec.safety_threshold,
            evaluated_candidates=[
                RecourseCandidateSchema(
                    variable=c.variable,
                    delta_pct=c.delta_pct,
                    current_value=c.current_value,
                    target_value=c.target_value,
                    predicted_risk=c.predicted_risk,
                    risk_reduction=c.risk_reduction,
                    feasible=c.feasible,
                )
                for c in rec.evaluated_candidates
            ],
        )

    def explain_run(self, req: ExplainRequest) -> ExplainResponse:
        """Run natural-language causal explanation, placebo refutation, and E-value audit."""
        artifacts = self._ensure_scm(req.run_id, target_var=req.target_var)
        scm = artifacts.scm
        discovery = artifacts.discovery
        if scm is None or discovery is None:
            raise RuntimeError("Discovery/SCM initialization unexpectedly failed.")

        target_var = req.target_var or artifacts.target_var
        history = artifacts.stream.data.tail(10)
        try:
            rec = recommend_minimal_recourse(
                scm=scm,
                history=history,
                node_metadata=artifacts.node_metadata,
                config=RecourseConfig(
                    target_var=target_var,
                    safety_threshold=req.safety_threshold,
                    horizon_steps=req.horizon_steps,
                    n_rollouts=60,
                    seed=req.seed,
                ),
            )
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc

        report = explain_and_refute(
            data=artifacts.stream.data,
            dag=discovery.dag,
            scm=scm,
            recommendation=rec,
            node_metadata=artifacts.node_metadata,
            config=ExplanationConfig(
                target_var=target_var,
                horizon_steps=req.horizon_steps,
                n_placebo_trials=req.n_placebo_trials,
                n_sensitivity_trials=req.n_sensitivity_trials,
                seed=req.seed,
            ),
        )

        self.db.log_intervention_audit(
            run_id=req.run_id,
            variable=rec.variable,
            delta_pct=rec.delta_pct,
            baseline_risk=report.baseline_risk,
            predicted_risk=report.intervened_risk,
            e_value=report.e_value,
            placebo_effect=report.placebo_effect,
        )
        self.db.update_run_status(run_id=req.run_id, status="ready")

        return ExplainResponse(
            run_id=req.run_id,
            summary=report.summary,
            root_cause_variable=report.root_cause_variable,
            target_var=report.target_var,
            causal_paths=report.causal_paths,
            spurious_correlates=[
                SpuriousCorrelateSchema(
                    variable=s.variable,
                    observational_correlation=s.observational_correlation,
                    interventional_risk_reduction=s.interventional_risk_reduction,
                )
                for s in report.spurious_correlates
            ],
            baseline_risk=report.baseline_risk,
            intervened_risk=report.intervened_risk,
            risk_reduction=report.risk_reduction,
            placebo_effect=report.placebo_effect,
            placebo_passed=report.placebo_passed,
            confounder_sensitivity_score=report.confounder_sensitivity_score,
            confounder_mean_effect=report.confounder_mean_effect,
            confounder_std_effect=report.confounder_std_effect,
            confounder_passed=report.confounder_passed,
            risk_ratio=report.risk_ratio,
            e_value=report.e_value,
            all_checks_passed=report.all_checks_passed,
        )

    def list_audits(self, run_id: str) -> list[InterventionAuditSchema]:
        """List persisted intervention audit entries for ``run_id``."""
        if self.db.get_run(run_id) is None:
            raise RunNotFoundError(f"Run '{run_id}' not found.")
        rows = self.db.list_intervention_audits(run_id)
        return [InterventionAuditSchema(**row) for row in rows]
