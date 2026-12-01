"""Tests and head-to-head benchmarks for the Combined Differentiable Causal Engine."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causaltwin.benchmark_data import NodeMetadata, generate_benchmark_dataset
from causaltwin.discovery import DiscoveryConfig, detect_causal_drift, discover_causal_dag
from causaltwin.ingestion import synchronize_dual_stream
from causaltwin.recommender import RecourseConfig, _actuator_bounds, recommend_minimal_recourse
from causaltwin.scm import DoEngine, SCMConfig, StructuralCausalModel


def test_pi_dynotears_discovers_dag_and_enforces_physics_priors() -> None:
    ds = generate_benchmark_dataset(n_steps=250, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)

    result = discover_causal_dag(
        data=stream.data,
        node_metadata=ds.node_metadata,
        target_var="Failure_Risk",
        config=DiscoveryConfig(
            max_lag=2,
            method="dynotears",
            physics_priors={("Feed_Rate", "Machine_Temp"): 0.0},
            seed=42,
        ),
    )

    assert result.method_used == "dynotears"
    assert nx.is_directed_acyclic_graph(result.dag)
    assert ("Feed_Rate", "Machine_Temp") not in result.dag.edges
    assert ("Symptom_Z", "Failure_Risk") not in result.dag.edges
    assert ("Machine_Temp", "Failure_Risk") in result.dag.edges


def test_causal_drift_detection_flags_regime_shift() -> None:
    ds = generate_benchmark_dataset(n_steps=200, seed=42)
    base_res = discover_causal_dag(
        ds.telemetry.iloc[:100],
        node_metadata=ds.node_metadata,
        config=DiscoveryConfig(method="dynotears", seed=42),
    )

    # Inject a structural regime shift in the second window
    shifted = ds.telemetry.iloc[100:].copy().reset_index(drop=True)
    shifted["Machine_Temp"] = shifted["Machine_Temp"] + 0.8 * shifted["Feed_Rate"]
    curr_res = discover_causal_dag(
        shifted,
        node_metadata=ds.node_metadata,
        config=DiscoveryConfig(method="dynotears", seed=42),
    )

    report = detect_causal_drift(
        base_res.adjacency_matrix, curr_res.adjacency_matrix, threshold=0.05
    )
    assert report.frobenius_drift > 0.05
    assert report.regime_shift_detected is True


def test_neural_scm_outperforms_linear_ridge_on_nonlinear_system() -> None:
    rng = np.random.default_rng(123)
    n = 350
    u1 = rng.uniform(-2.0, 2.0, size=n)
    u2 = rng.uniform(-2.0, 2.0, size=n)
    # Strongly non-linear quadratic + interaction mechanism
    temp = 50.0 + 6.0 * (u1**2) + 3.0 * np.tanh(u2) + rng.normal(0.0, 0.2, size=n)
    logits = 0.25 * (temp - 62.0)
    risk = 1.0 / (1.0 + np.exp(-logits))

    df = pd.DataFrame({"Actuator_A": u1, "Actuator_B": u2, "Temp": temp, "Failure_Risk": risk})
    dag = nx.DiGraph(
        [("Actuator_A", "Temp"), ("Actuator_B", "Temp"), ("Temp", "Failure_Risk")]
    )
    meta = {
        "Actuator_A": NodeMetadata("Actuator_A", "actuator", True, 0, "u", (-2.0, 2.0)),
        "Actuator_B": NodeMetadata("Actuator_B", "actuator", True, 0, "u", (-2.0, 2.0)),
        "Temp": NodeMetadata("Temp", "sensor", False, 1, "C", (30.0, 120.0)),
        "Failure_Risk": NodeMetadata("Failure_Risk", "failure", False, 2, "prob", (0.0, 1.0)),
    }

    linear_scm = StructuralCausalModel.fit(
        df, dag, node_metadata=meta, config=SCMConfig(backend="native", use_autoregressive=False)
    )
    neural_scm = StructuralCausalModel.fit(
        df,
        dag,
        node_metadata=meta,
        config=SCMConfig(backend="neural", use_autoregressive=False, torch_epochs=250, seed=42),
    )

    # Compare interventional accuracy on do(Actuator_A = 2.0, Actuator_B = 0.0) -> true Temp ~ 74.0
    test_hist = df.iloc[[0]].copy()
    lin_do = DoEngine(linear_scm).do(
        test_hist, {"Actuator_A": 2.0, "Actuator_B": 0.0}, horizon_steps=3
    )
    neu_do = DoEngine(neural_scm).do(
        test_hist, {"Actuator_A": 2.0, "Actuator_B": 0.0}, horizon_steps=3
    )

    true_temp = 50.0 + 6.0 * (2.0**2)
    lin_err = abs(lin_do.intervened_final["Temp"] - true_temp)
    neu_err = abs(neu_do.intervened_final["Temp"] - true_temp)
    assert neu_err < lin_err * 0.5

    # Level-3 noise abduction must recover zero-centered residuals
    noise = neural_scm.abduct_noise(df)
    assert abs(float(np.mean(noise["Temp"]))) < 0.5


def test_combined_differentiable_pipeline_end_to_end_and_mpcc() -> None:
    ds = generate_benchmark_dataset(n_steps=250, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)

    disc = discover_causal_dag(
        stream.data,
        node_metadata=ds.node_metadata,
        config=DiscoveryConfig(method="dynotears", max_lag=2, seed=42),
    )
    scm = StructuralCausalModel.fit(
        stream.data,
        disc.dag,
        node_metadata=ds.node_metadata,
        config=SCMConfig(backend="neural", torch_epochs=150, seed=42),
    )
    rec = recommend_minimal_recourse(
        scm=scm,
        history=stream.data.tail(10),
        node_metadata=ds.node_metadata,
        config=RecourseConfig(
            method="mpcc",
            safety_threshold=0.20,
            horizon_steps=30,
            n_rollouts=60,
            seed=42,
        ),
    )

    assert scm.backend_used == "neural"
    assert rec.feasible is True
    assert rec.variable == "Actuator_X"
    assert rec.predicted_risk < 0.20
    assert "Symptom_Z" not in rec.interventions


def test_rollout_tensor_matches_deterministic_and_freezes_module_grads() -> None:
    import torch

    ds = generate_benchmark_dataset(n_steps=120, seed=7)
    scm = StructuralCausalModel.fit(
        ds.telemetry,
        ds.ground_truth_dag,
        node_metadata=ds.node_metadata,
        config=SCMConfig(backend="neural", torch_epochs=60, seed=7),
    )
    hist = ds.telemetry.tail(5)

    det = scm.rollout_deterministic(hist, horizon_steps=10, interventions={"Actuator_X": 55.0})
    # Float intervention should be accepted without TypeError
    ten_float = scm.rollout_tensor(hist, interventions={"Actuator_X": 55.0}, horizon_steps=10)
    assert float(ten_float["Failure_Risk"].item()) == pytest.approx(
        float(det["Failure_Risk"].iloc[-1]), abs=1e-4
    )

    # Gradient should flow to intervention tensor while neural_module params stay frozen
    u = torch.tensor(55.0, dtype=torch.float32, requires_grad=True)
    ten_grad = scm.rollout_tensor(hist, interventions={"Actuator_X": u}, horizon_steps=10)
    ten_grad["Failure_Risk"].backward()
    assert u.grad is not None
    for eq in scm.equations.values():
        if eq.neural_module is not None:
            for param in eq.neural_module.parameters():
                assert param.grad is None

    with pytest.raises(ValueError, match="horizon_steps"):
        scm.rollout_tensor(hist, interventions={"Actuator_X": 55.0}, horizon_steps=0)


def test_dynotears_edge_cases_and_drift_negative_case() -> None:
    ds = generate_benchmark_dataset(n_steps=100, seed=3)
    # Small dataset (10 rows) with max_lag=5 should clamp safely without empty tensor / NaN
    tiny_res = discover_causal_dag(
        ds.telemetry.iloc[:10],
        node_metadata=ds.node_metadata,
        config=DiscoveryConfig(method="dynotears", max_lag=5, seed=3),
    )
    assert nx.is_directed_acyclic_graph(tiny_res.dag)

    # max_lag=0 should also work cleanly
    lag0_res = discover_causal_dag(
        ds.telemetry.iloc[:60],
        node_metadata=ds.node_metadata,
        config=DiscoveryConfig(method="dynotears", max_lag=0, seed=3),
    )
    assert nx.is_directed_acyclic_graph(lag0_res.dag)

    # Identical adjacency matrices should report zero drift
    stable = detect_causal_drift(lag0_res.adjacency_matrix, lag0_res.adjacency_matrix)
    assert stable.frobenius_drift == 0.0
    assert stable.regime_shift_detected is False

    # NaN input must raise ValueError
    bad = ds.telemetry.iloc[:20].copy()
    bad.loc[0, "Machine_Temp"] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        discover_causal_dag(bad, config=DiscoveryConfig(method="dynotears"))


def test_small_dataset_lag_clamping_and_actuator_bounds() -> None:
    ds = generate_benchmark_dataset(n_steps=20, seed=9)
    small_df = ds.telemetry.iloc[:15].copy()
    dag = nx.DiGraph([("Actuator_X", "Machine_Temp"), ("Machine_Temp", "Failure_Risk")])
    dag.edges["Actuator_X", "Machine_Temp"]["lag"] = 3
    scm = StructuralCausalModel.fit(small_df, dag, node_metadata=ds.node_metadata)
    assert scm.equations["Machine_Temp"].parents == [("Actuator_X", 1)]

    # Noise abduction covers root and probability nodes
    noise = scm.abduct_noise(small_df)
    assert "Actuator_X" in noise and "Failure_Risk" in noise

    # Out-of-bounds cur_val with slew_rate_max_pct must never return lo > hi
    meta = NodeMetadata("Act", "actuator", True, 0, "u", (0.0, 100.0))
    cfg = RecourseConfig(slew_rate_max_pct=10.0)
    lo, hi = _actuator_bounds("Act", cur_val=150.0, meta=meta, cfg=cfg)
    assert lo <= hi
    assert hi <= 100.0
