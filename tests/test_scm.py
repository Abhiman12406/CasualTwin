"""Unit tests for causaltwin.scm."""

from __future__ import annotations

import networkx as nx
import pytest

from causaltwin.benchmark_data import generate_benchmark_dataset
from causaltwin.discovery import discover_causal_dag
from causaltwin.ingestion import synchronize_dual_stream
from causaltwin.scm import DoEngine, SCMConfig, StructuralCausalModel


def test_scm_rejects_cyclic_graph() -> None:
    ds = generate_benchmark_dataset(n_steps=60, seed=42)
    cyclic = nx.DiGraph([("Actuator_X", "Machine_Temp"), ("Machine_Temp", "Actuator_X")])
    with pytest.raises(ValueError, match="strict DAG"):
        StructuralCausalModel.fit(ds.telemetry, cyclic, node_metadata=ds.node_metadata)


def test_do_engine_severs_incoming_edges_and_separates_actuator_from_symptom() -> None:
    ds = generate_benchmark_dataset(n_steps=300, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)
    disc = discover_causal_dag(stream.data, node_metadata=ds.node_metadata)
    scm = StructuralCausalModel.fit(stream.data, disc.dag, node_metadata=ds.node_metadata)
    engine = DoEngine(scm)

    # Graphical surgery on Machine_Temp must sever all incoming edges to Machine_Temp
    mutilated = engine.mutilate_graph({"Machine_Temp": 65.0})
    assert list(mutilated.in_edges("Machine_Temp")) == []
    assert ("Machine_Temp", "Failure_Risk") in mutilated.edges

    tail_history = stream.data.tail(10)

    # Intervening on Actuator_X reduces Machine_Temp and Failure_Risk, leaves Feed_Rate unchanged
    act_res = engine.do(tail_history, {"Actuator_X": 50.0}, horizon_steps=30)
    assert act_res.delta["Machine_Temp"] < -10.0
    assert act_res.delta["Failure_Risk"] < -0.40
    assert act_res.intervened_final["Failure_Risk"] < 0.25
    assert act_res.delta["Feed_Rate"] == pytest.approx(0.0)

    # Intervening on Symptom_Z produces zero causal change on Failure_Risk or Machine_Temp
    sym_res = engine.do(tail_history, {"Symptom_Z": 1.5}, horizon_steps=30)
    assert sym_res.delta["Failure_Risk"] == pytest.approx(0.0, abs=1e-9)
    assert sym_res.delta["Machine_Temp"] == pytest.approx(0.0, abs=1e-9)
    assert sym_res.intervened_final["Symptom_Z"] == pytest.approx(1.5)


def test_scm_supports_dict_history_and_torch_backend() -> None:
    ds = generate_benchmark_dataset(n_steps=150, seed=7)
    scm = StructuralCausalModel.fit(
        ds.telemetry,
        ds.ground_truth_dag,
        node_metadata=ds.node_metadata,
        config=SCMConfig(backend="torch", torch_epochs=60, seed=7),
    )
    assert scm.backend_used == "torch"
    engine = DoEngine(scm)
    current = ds.telemetry.iloc[-1].to_dict()
    res = engine.do(current, {"Symptom_Z": 2.0}, horizon_steps=15)
    assert res.delta["Failure_Risk"] == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError, match="not in SCM"):
        engine.do(current, {"NonExistent": 1.0})
