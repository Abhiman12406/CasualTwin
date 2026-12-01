"""Unit tests for causaltwin.discovery."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causaltwin.benchmark_data import generate_benchmark_dataset
from causaltwin.discovery import DiscoveryConfig, discover_causal_dag, partial_correlation
from causaltwin.ingestion import IngestionConfig, synchronize_dual_stream


def test_partial_correlation_removes_confounded_spurious_link() -> None:
    rng = np.random.default_rng(123)
    z = rng.normal(0.0, 1.0, size=400)
    x = 2.0 * z + rng.normal(0.0, 0.2, size=400)
    y = -1.5 * z + rng.normal(0.0, 0.2, size=400)

    raw_r, _ = partial_correlation(x, y, None)
    part_r, part_p = partial_correlation(x, y, z)
    assert abs(raw_r) > 0.8
    assert abs(part_r) < 0.15
    assert part_p > 0.01


def test_discover_causal_dag_recovers_benchmark_structure() -> None:
    ds = generate_benchmark_dataset(n_steps=300, seed=42)
    stream = synchronize_dual_stream(
        ds.telemetry,
        ds.events,
        config=IngestionConfig(dt_seconds=1.0, event_half_life_seconds=5.0),
    )

    result = discover_causal_dag(
        data=stream.data,
        node_metadata=ds.node_metadata,
        target_var="Failure_Risk",
        config=DiscoveryConfig(max_lag=2, alpha=0.05, method="native"),
    )

    assert result.method_used == "native"
    assert nx.is_directed_acyclic_graph(result.dag)
    assert ("Actuator_X", "Machine_Temp") in result.dag.edges
    assert ("Machine_Temp", "Failure_Risk") in result.dag.edges
    assert ("Machine_Temp", "Symptom_Z") in result.dag.edges
    assert ("Symptom_Z", "Failure_Risk") not in result.dag.edges
    assert ("Symptom_Z", "Machine_Temp") not in result.dag.edges
    assert result.correlation_with_target["Symptom_Z"] > 0.4


def test_discover_causal_dag_respects_forbidden_edges_and_tier_constraints() -> None:
    ds = generate_benchmark_dataset(n_steps=200, seed=7)
    cfg = DiscoveryConfig(
        forbidden_edges=(("Actuator_X", "Machine_Temp"),),
        enforce_tier_order=True,
    )
    result = discover_causal_dag(
        data=ds.telemetry,
        node_metadata=ds.node_metadata,
        config=cfg,
    )

    assert nx.is_directed_acyclic_graph(result.dag)
    assert ("Actuator_X", "Machine_Temp") not in result.dag.edges
    for u, v in result.dag.edges:
        assert ds.node_metadata[u].tier <= ds.node_metadata[v].tier


def test_discover_causal_dag_validates_inputs_and_tigramite_fallback() -> None:
    tiny = pd.DataFrame({"timestamp": [0.0, 1.0], "A": [1.0, 2.0], "B": [2.0, 3.0]})
    with pytest.raises(ValueError, match="at least 10 rows"):
        discover_causal_dag(tiny)

    ds = generate_benchmark_dataset(n_steps=100, seed=1)
    auto_res = discover_causal_dag(
        ds.telemetry,
        node_metadata=ds.node_metadata,
        config=DiscoveryConfig(method="auto"),
    )
    assert nx.is_directed_acyclic_graph(auto_res.dag)
    assert auto_res.method_used in {"native", "tigramite"}

    with pytest.raises(ValueError, match="Unsupported discovery method"):
        discover_causal_dag(ds.telemetry, config=DiscoveryConfig(method="invalid"))
