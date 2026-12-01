"""Pydantic v2 request and response schemas for the CausalTwin REST & WebSocket API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Service health status and database connectivity check."""

    status: str
    version: str
    duckdb_connected: bool
    sqlite_connected: bool


class NodeMetadataSchema(BaseModel):
    """Domain metadata and controllability constraints for a variable."""

    model_config = ConfigDict(from_attributes=True)

    name: str
    role: str
    controllable: bool
    tier: int
    unit: str = ""
    bounds: tuple[float, float] | None = None


class DatasetInfo(BaseModel):
    """Catalog metadata describing a built-in or uploaded dataset connector."""

    dataset_id: str
    name: str
    description: str
    default_scenario: str
    scenarios: list[str]
    target_var: str
    channels: list[NodeMetadataSchema]
    available_locally: bool = True


class BenchmarkRunCreateRequest(BaseModel):
    """Request payload to generate and persist a synthetic benchmark run."""

    scenario_name: str = Field(default="valve_stiction", min_length=1, max_length=120)
    n_steps: int = Field(default=300, ge=20, le=5000)
    dt_seconds: float = Field(default=1.0, gt=0.0, le=3600.0)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    auto_discover: bool = False


class DatasetLoadRequest(BaseModel):
    """Request payload to load a built-in benchmark dataset connector into DuckDB/SQLite."""

    dataset_source: Literal["synthetic", "tep", "cmapss", "swat"] = "synthetic"
    scenario_name: str = Field(default="default", min_length=1, max_length=120)
    n_steps: int = Field(default=300, ge=20, le=10000)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    fixture_path: str | None = None
    auto_discover: bool = False


class RunSummary(BaseModel):
    """Operational metadata summary for a persisted CausalTwin run."""

    run_id: str
    dataset_source: str
    scenario_name: str
    seed: int | None = None
    status: str
    created_at: str
    target_var: str = "Failure_Risk"
    n_points: int = 0
    n_events: int = 0
    channels: list[NodeMetadataSchema] = Field(default_factory=list)


class TelemetryPoint(BaseModel):
    """Single timestamped multivariate telemetry slice."""

    timestamp_s: float
    values: dict[str, float]


class DiscreteEventRecord(BaseModel):
    """Asynchronous discrete event persisted in DuckDB."""

    timestamp_s: float
    event_type: str
    severity: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class TelemetryResponse(BaseModel):
    """Windowed multivariate telemetry and discrete events for a run."""

    run_id: str
    channels: list[str]
    node_metadata: dict[str, NodeMetadataSchema]
    points: list[TelemetryPoint]
    events: list[DiscreteEventRecord]
    total_points: int


class DiscoveryRequest(BaseModel):
    """Request payload to run dynamic time-lagged causal DAG discovery."""

    run_id: str = Field(..., min_length=1)
    max_lag: int = Field(default=2, ge=0, le=10)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    min_abs_corr: float = Field(default=0.10, ge=0.0, lt=1.0)
    method: Literal["auto", "native", "tigramite", "dynotears"] = "dynotears"
    target_var: str | None = None


class GraphNodeSchema(BaseModel):
    """Node entry in a discovered causal DAG with observational vs. causal metrics."""

    id: str
    role: str
    controllable: bool
    tier: int
    unit: str = ""
    bounds: tuple[float, float] | None = None
    observational_correlation: float = 0.0
    interventional_risk_reduction: float = 0.0


class GraphEdgeSchema(BaseModel):
    """Directed time-lagged causal edge in a discovered DAG."""

    source: str
    target: str
    lag: int
    weight: float
    p_value: float
    score: float


class CorrelationVsInterventionSchema(BaseModel):
    """Comparison of Level 1 correlation vs. Level 2 interventional risk reduction."""

    variable: str
    observational_correlation: float
    interventional_risk_reduction: float
    controllable: bool


class CausalGraphResponse(BaseModel):
    """Discovered dynamic DAG snapshot and Level 1 vs. Level 2 comparison."""

    graph_id: str
    run_id: str
    method_used: str
    target_var: str
    is_dag: bool
    nodes: list[GraphNodeSchema]
    edges: list[GraphEdgeSchema]
    correlation_vs_intervention: list[CorrelationVsInterventionSchema]
    created_at: str


class InterventionRequest(BaseModel):
    """Request payload for Pearl do-calculus what-if simulation."""

    run_id: str = Field(..., min_length=1)
    variable: str = Field(..., min_length=1)
    delta_pct: float = Field(..., ge=-90.0, le=200.0)
    horizon_steps: int = Field(default=30, ge=5, le=200)
    n_rollouts: int = Field(default=100, ge=10, le=1000)
    target_var: str | None = None
    seed: int | None = Field(default=42, ge=0, le=2_147_483_647)


class TrajectorySeriesSchema(BaseModel):
    """Monte Carlo forward rollout statistics across horizon steps."""

    steps: list[int]
    mean: list[float]
    p05: list[float]
    p50: list[float]
    p95: list[float]
    std: list[float]


class SimulationResponse(BaseModel):
    """Baseline vs. intervened Monte Carlo what-if simulation response."""

    audit_id: str
    run_id: str
    variable: str
    delta_pct: float
    current_value: float
    intervened_value: float
    target_var: str
    horizon_steps: int
    n_rollouts: int
    baseline_final_risk: float
    intervened_final_risk: float
    risk_reduction: float
    relative_risk_ratio: float
    e_value: float
    baseline_trajectory: TrajectorySeriesSchema
    intervened_trajectory: TrajectorySeriesSchema
    all_baseline: dict[str, TrajectorySeriesSchema] = Field(default_factory=dict)
    all_intervened: dict[str, TrajectorySeriesSchema] = Field(default_factory=dict)
    mutilated_edges_removed: list[tuple[str, str]] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    """Request payload for constrained minimal actionable recourse search."""

    run_id: str = Field(..., min_length=1)
    safety_threshold: float = Field(default=0.20, gt=0.0, lt=1.0)
    horizon_steps: int = Field(default=30, ge=5, le=200)
    n_rollouts: int = Field(default=80, ge=10, le=1000)
    target_var: str | None = None
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class RecourseCandidateSchema(BaseModel):
    """Evaluated controllable candidate action."""

    variable: str
    delta_pct: float
    current_value: float
    target_value: float
    predicted_risk: float
    risk_reduction: float
    feasible: bool


class RecommendResponse(BaseModel):
    """Minimal actionable recourse recommendation under controllability bounds."""

    run_id: str
    feasible: bool
    variable: str
    interventions: dict[str, float]
    delta_pct: float
    delta_abs: float
    current_value: float
    target_value: float
    baseline_risk: float
    predicted_risk: float
    risk_reduction: float
    safety_threshold: float
    evaluated_candidates: list[RecourseCandidateSchema]


class ExplainRequest(BaseModel):
    """Request payload for natural-language causal diagnostics and refutation checks."""

    run_id: str = Field(..., min_length=1)
    safety_threshold: float = Field(default=0.20, gt=0.0, lt=1.0)
    horizon_steps: int = Field(default=30, ge=5, le=200)
    n_placebo_trials: int = Field(default=5, ge=1, le=20)
    n_sensitivity_trials: int = Field(default=25, ge=5, le=100)
    target_var: str | None = None
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class SpuriousCorrelateSchema(BaseModel):
    """Observational correlate rejected due to near-zero interventional effect."""

    variable: str
    observational_correlation: float
    interventional_risk_reduction: float


class ExplainResponse(BaseModel):
    """Natural-language diagnostics and falsification/E-value audit results."""

    run_id: str
    summary: str
    root_cause_variable: str
    target_var: str
    causal_paths: list[list[str]]
    spurious_correlates: list[SpuriousCorrelateSchema]
    baseline_risk: float
    intervened_risk: float
    risk_reduction: float
    placebo_effect: float
    placebo_passed: bool
    confounder_sensitivity_score: float
    confounder_mean_effect: float
    confounder_std_effect: float
    confounder_passed: bool
    risk_ratio: float
    e_value: float
    all_checks_passed: bool


class InterventionAuditSchema(BaseModel):
    """Persisted intervention simulation audit log entry."""

    audit_id: str
    run_id: str
    variable: str
    delta_pct: float
    baseline_risk: float
    predicted_risk: float
    e_value: float | None = None
    placebo_effect: float | None = None
    created_at: str
