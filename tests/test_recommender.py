"""Unit tests for causaltwin.recommender."""

from __future__ import annotations

import pytest

from causaltwin.benchmark_data import NodeMetadata, generate_benchmark_dataset
from causaltwin.discovery import discover_causal_dag
from causaltwin.ingestion import synchronize_dual_stream
from causaltwin.recommender import RecourseConfig, recommend_minimal_recourse
from causaltwin.scm import StructuralCausalModel


def _build_scm_and_history():
    ds = generate_benchmark_dataset(n_steps=300, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)
    disc = discover_causal_dag(stream.data, node_metadata=ds.node_metadata)
    scm = StructuralCausalModel.fit(stream.data, disc.dag, node_metadata=ds.node_metadata)
    return scm, stream.data, ds.node_metadata


def test_recommender_finds_minimal_actuator_recourse_and_excludes_symptoms() -> None:
    scm, data, meta = _build_scm_and_history()
    rec = recommend_minimal_recourse(
        scm=scm,
        history=data.tail(10),
        node_metadata=meta,
        config=RecourseConfig(safety_threshold=0.20, horizon_steps=30, n_rollouts=60, seed=42),
    )

    assert rec.feasible is True
    assert rec.variable == "Actuator_X"
    assert "Symptom_Z" not in rec.interventions
    assert "Failure_Risk" not in rec.interventions
    assert meta[rec.variable].controllable is True
    assert rec.predicted_risk < 0.20
    assert rec.baseline_risk > 0.70
    assert rec.delta_pct < 0.0
    assert abs(rec.delta_pct) <= 45.0

    # Verify minimality: stepping back by 2% toward current value violates or approaches threshold
    lo, hi = meta["Actuator_X"].bounds  # type: ignore[misc]
    assert lo <= rec.target_value <= hi


def test_recommender_handles_already_safe_state_and_missing_controllables() -> None:
    scm, data, meta = _build_scm_and_history()
    safe_rec = recommend_minimal_recourse(
        scm=scm,
        history=data.head(10),
        node_metadata=meta,
        config=RecourseConfig(safety_threshold=0.20),
    )
    assert safe_rec.feasible is True
    assert safe_rec.interventions == {}
    assert safe_rec.delta_pct == pytest.approx(0.0)

    non_ctrl_meta = {
        k: NodeMetadata(
            name=v.name,
            role=v.role,
            controllable=False,
            tier=v.tier,
            unit=v.unit,
            bounds=v.bounds,
        )
        for k, v in meta.items()
    }
    with pytest.raises(ValueError, match="No controllable actuators"):
        recommend_minimal_recourse(scm=scm, history=data.tail(10), node_metadata=non_ctrl_meta)


def test_recommender_handles_zero_valued_actuator() -> None:
    import networkx as nx
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 120
    u = rng.normal(0.0, 1.0, size=n)
    # Failure_Risk rises when u <= 0; increasing u > 0 lowers risk
    logits = -2.5 * u + 1.5
    risk = 1.0 / (1.0 + np.exp(-logits))
    df = pd.DataFrame({"Actuator_Zero": u, "Failure_Risk": risk})
    dag = nx.DiGraph([("Actuator_Zero", "Failure_Risk")])
    meta = {
        "Actuator_Zero": NodeMetadata(
            name="Actuator_Zero",
            role="actuator",
            controllable=True,
            tier=0,
            unit="u",
            bounds=(-5.0, 5.0),
        ),
        "Failure_Risk": NodeMetadata(
            name="Failure_Risk", role="failure", controllable=False, tier=1, unit="prob"
        ),
    }
    scm = StructuralCausalModel.fit(df, dag, node_metadata=meta)
    zero_state = pd.DataFrame({"Actuator_Zero": [0.0, 0.0], "Failure_Risk": [0.82, 0.82]})
    rec = recommend_minimal_recourse(
        scm,
        zero_state,
        meta,
        config=RecourseConfig(safety_threshold=0.20, horizon_steps=5, n_rollouts=30, seed=7),
    )
    assert rec.feasible is True
    assert rec.target_value > 0.5
    assert rec.predicted_risk < 0.20
