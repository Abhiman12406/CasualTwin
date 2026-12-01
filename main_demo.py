"""End-to-end CausalTwin CLI demonstration and visualization export."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from causaltwin.benchmark_data import BenchmarkDataset, generate_benchmark_dataset
from causaltwin.discovery import DiscoveryConfig, DiscoveryResult, discover_causal_dag
from causaltwin.explanation import ExplanationConfig, ExplanationReport, explain_and_refute
from causaltwin.ingestion import IngestedStream, IngestionConfig, synchronize_dual_stream
from causaltwin.recommender import (
    RecourseConfig,
    RecourseRecommendation,
    recommend_minimal_recourse,
)
from causaltwin.scm import SCMConfig, StructuralCausalModel
from causaltwin.simulator import SimulationConfig, SimulationResult, WhatIfSimulator
from causaltwin.visualizer import (
    CorrelationVsInterventionMetric,
    VisualizationOutputs,
    export_all_visualizations,
)


@dataclass
class DemoResult:
    """Complete structured output from the end-to-end CausalTwin demo pipeline."""

    dataset: BenchmarkDataset
    stream: IngestedStream
    discovery: DiscoveryResult
    scm: StructuralCausalModel
    metrics: list[CorrelationVsInterventionMetric]
    actuator_simulation: SimulationResult
    symptom_simulation: SimulationResult
    recommendation: RecourseRecommendation
    explanation: ExplanationReport
    visualizations: VisualizationOutputs
    elapsed_seconds: float


def run_demo(
    output_dir: str | Path = "visualizations",
    n_steps: int = 300,
    seed: int = 42,
) -> DemoResult:
    """Execute the complete CausalTwin causal discovery, simulation, recourse, and audit flow."""
    t_start = time.perf_counter()

    dataset = generate_benchmark_dataset(n_steps=n_steps, dt_seconds=1.0, seed=seed)
    stream = synchronize_dual_stream(
        telemetry=dataset.telemetry,
        events=dataset.events,
        config=IngestionConfig(dt_seconds=1.0, event_half_life_seconds=5.0),
    )
    discovery = discover_causal_dag(
        data=stream.data,
        node_metadata=dataset.node_metadata,
        target_var="Failure_Risk",
        config=DiscoveryConfig(max_lag=2, alpha=0.05, method="dynotears", seed=seed),
    )
    scm = StructuralCausalModel.fit(
        data=stream.data,
        dag=discovery.dag,
        node_metadata=dataset.node_metadata,
        config=SCMConfig(backend="neural", seed=seed),
    )

    history = stream.data.tail(10)
    recommendation = recommend_minimal_recourse(
        scm=scm,
        history=history,
        node_metadata=dataset.node_metadata,
        config=RecourseConfig(
            safety_threshold=0.20,
            horizon_steps=30,
            n_rollouts=80,
            method="mpcc",
            seed=seed,
        ),
    )

    simulator = WhatIfSimulator(scm)
    sim_cfg = SimulationConfig(
        horizon_steps=30, n_rollouts=100, target_var="Failure_Risk", seed=seed
    )

    actuator_sim = simulator.simulate_delta(
        history=history,
        variable=recommendation.variable,
        delta_pct=recommendation.delta_pct,
        config=sim_cfg,
    )
    symptom_sim = simulator.simulate_delta(
        history=history,
        variable="Symptom_Z",
        delta_pct=recommendation.delta_pct if recommendation.delta_pct != 0.0 else -30.0,
        config=sim_cfg,
    )

    probe_delta = recommendation.delta_pct if recommendation.delta_pct != 0.0 else -30.0
    metrics: list[CorrelationVsInterventionMetric] = []
    for var in ["Actuator_X", "Feed_Rate", "Symptom_Z"]:
        if var not in scm.variables:
            continue
        probe_sim = simulator.simulate_delta(history, var, delta_pct=probe_delta, config=sim_cfg)
        meta = dataset.node_metadata.get(var)
        metrics.append(
            CorrelationVsInterventionMetric(
                variable=var,
                observational_correlation=discovery.correlation_with_target.get(var, 0.0),
                interventional_risk_reduction=probe_sim.risk_reduction,
                controllable=meta.controllable if meta else False,
            )
        )

    explanation = explain_and_refute(
        data=stream.data,
        dag=discovery.dag,
        scm=scm,
        recommendation=recommendation,
        node_metadata=dataset.node_metadata,
        config=ExplanationConfig(seed=seed),
    )

    outputs = export_all_visualizations(
        stream=stream,
        discovery=discovery,
        metrics=metrics,
        actuator_sim=actuator_sim,
        symptom_sim=symptom_sim,
        recommendation=recommendation,
        explanation=explanation,
        node_metadata=dataset.node_metadata,
        output_dir=output_dir,
    )

    elapsed = time.perf_counter() - t_start
    return DemoResult(
        dataset=dataset,
        stream=stream,
        discovery=discovery,
        scm=scm,
        metrics=metrics,
        actuator_simulation=actuator_sim,
        symptom_simulation=symptom_sim,
        recommendation=recommendation,
        explanation=explanation,
        visualizations=outputs,
        elapsed_seconds=elapsed,
    )


def main() -> None:
    """CLI entrypoint for running the CausalTwin end-to-end demonstration."""
    res = run_demo(output_dir="visualizations", n_steps=300, seed=42)
    print("=" * 72)
    print("CausalTwin™ End-to-End Pipeline Summary")
    print("=" * 72)
    print(f"Discovery Method: {res.discovery.method_used}")
    print(
        f"Discovered Edges: {[(e.source, e.target, f'lag={e.lag}') for e in res.discovery.edges]}"
    )
    print("\nLevel 1 Correlation vs. Level 2 Interventional Risk Reduction:")
    for m in res.metrics:
        print(
            f"  - {m.variable:12s} | corr={m.observational_correlation:+.3f} | "
            f"do() risk reduction={m.interventional_risk_reduction:+.1%} | "
            f"controllable={m.controllable}"
        )
    rec = res.recommendation
    print(
        f"\nMinimal Recourse: do({rec.variable} {rec.delta_pct:+.1f}%)"
        f" -> Risk {rec.baseline_risk:.1%} -> {rec.predicted_risk:.1%}"
    )
    print(
        f"Refutation Suite: Placebo={res.explanation.placebo_effect:.4f} "
        f"({'PASS' if res.explanation.placebo_passed else 'FAIL'}), "
        f"Confounder Stability={res.explanation.confounder_sensitivity_score:.3f}, "
        f"Protective E-Value={res.explanation.e_value:.2f}"
    )
    print(f"\nDiagnostics: {res.explanation.summary}")
    print(f"\nGenerated artifacts in {res.visualizations.dashboard_html.parent}:")
    print(f"  1. {res.visualizations.telemetry_png}")
    print(f"  2. {res.visualizations.correlation_vs_intervention_png}")
    print(f"  3. {res.visualizations.what_if_rollouts_png}")
    print(f"  4. {res.visualizations.dashboard_html}")
    print(f"Completed in {res.elapsed_seconds:.2f}s")


if __name__ == "__main__":
    main()
