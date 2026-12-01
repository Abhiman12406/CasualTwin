"""Unit tests for causaltwin.benchmark_data."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from causaltwin.benchmark_data import (
    build_ground_truth_dag,
    generate_benchmark_dataset,
    get_default_node_metadata,
)


def test_ground_truth_dag_is_acyclic_and_has_expected_edges() -> None:
    dag = build_ground_truth_dag()
    assert nx.is_directed_acyclic_graph(dag)
    assert ("Actuator_X", "Machine_Temp") in dag.edges
    assert ("Machine_Temp", "Failure_Risk") in dag.edges
    assert ("Machine_Temp", "Symptom_Z") in dag.edges
    assert ("Symptom_Z", "Failure_Risk") not in dag.edges


def test_generate_benchmark_dataset_is_reproducible() -> None:
    ds1 = generate_benchmark_dataset(n_steps=120, seed=42)
    ds2 = generate_benchmark_dataset(n_steps=120, seed=42)

    pd.testing.assert_frame_equal(ds1.telemetry, ds2.telemetry)
    pd.testing.assert_frame_equal(ds1.events, ds2.events)


def test_benchmark_dataset_properties_and_metadata() -> None:
    ds = generate_benchmark_dataset(n_steps=300, seed=7)
    meta = get_default_node_metadata()

    assert len(ds.telemetry) == 300
    assert not ds.telemetry.isna().any().any()
    assert ds.telemetry["Failure_Risk"].iloc[-1] > 0.70
    assert ds.telemetry["Failure_Risk"].iloc[0] < 0.20

    assert meta["Actuator_X"].controllable is True
    assert meta["Symptom_Z"].controllable is False
    assert meta["Failure_Risk"].controllable is False
