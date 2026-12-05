"""Unit tests for causaltwin.simulator."""

from __future__ import annotations

import numpy as np
import pytest

from causaltwin.benchmark_data import generate_benchmark_dataset
from causaltwin.discovery import discover_causal_dag
from causaltwin.ingestion import synchronize_dual_stream
from causaltwin.scm import StructuralCausalModel
from causaltwin.simulator import SimulationConfig, WhatIfSimulator


def _build_simulator() -> tuple[WhatIfSimulator, object]:
    ds = generate_benchmark_dataset(n_steps=300, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)
    disc = discover_causal_dag(stream.data, node_metadata=ds.node_metadata)
    scm = StructuralCausalModel.fit(stream.data, disc.dag, node_metadata=ds.node_metadata)
    return WhatIfSimulator(scm), stream.data.tail(10)


def test_simulator_envelopes_and_reproducibility() -> None:
    sim, history = _build_simulator()
    cfg = SimulationConfig(horizon_steps=30, n_rollouts=80, seed=99)

    res1 = sim.simulate_delta(history, "Actuator_X", delta_pct=-32.0, config=cfg)
    res2 = sim.simulate_delta(history, "Actuator_X", delta_pct=-32.0, config=cfg)

    for var in sim.scm.variables:
        b1 = res1.baseline[var]
        b2 = res2.baseline[var]
        i1 = res1.intervened[var]
        np.testing.assert_allclose(b1.mean, b2.mean)
        np.testing.assert_allclose(b1.p05, b2.p05)
        np.testing.assert_allclose(b1.p95, b2.p95)
        assert np.all(b1.p05 <= b1.mean + 1e-9)
        assert np.all(b1.mean <= b1.p95 + 1e-9)
        assert np.all(i1.p05 <= i1.mean + 1e-9)
        assert np.all(i1.mean <= i1.p95 + 1e-9)

    assert res1.baseline_final_risk > 0.70
    assert res1.intervened_final_risk < 0.25
    assert res1.risk_reduction > 0.45


def test_simulator_symptom_intervention_produces_zero_risk_reduction() -> None:
    sim, history = _build_simulator()
    cfg = SimulationConfig(horizon_steps=30, n_rollouts=60, seed=42)

    sym_res = sim.simulate_delta(history, "Symptom_Z", delta_pct=-35.0, config=cfg)
    assert sym_res.risk_reduction == pytest.approx(0.0, abs=1e-9)
    assert sym_res.relative_risk_ratio == pytest.approx(1.0, abs=1e-9)


def test_simulator_validates_inputs() -> None:
    sim, history = _build_simulator()
    with pytest.raises(ValueError, match="horizon_steps"):
        sim.simulate(history, config=SimulationConfig(horizon_steps=0))
    with pytest.raises(ValueError, match="n_rollouts"):
        sim.simulate(history, config=SimulationConfig(n_rollouts=0))
    with pytest.raises(ValueError, match="not found in SCM"):
        sim.simulate(history, config=SimulationConfig(target_var="Unknown"))
    with pytest.raises(ValueError, match="not in SCM"):
        sim.simulate(history, interventions={"Unknown": 1.0})


def test_simulator_precomputed_baseline_matches_uncached() -> None:
    from causaltwin.scm import SCMConfig

    ds = generate_benchmark_dataset(n_steps=200, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)
    disc = discover_causal_dag(stream.data, node_metadata=ds.node_metadata)
    scm = StructuralCausalModel.fit(
        stream.data,
        disc.dag,
        node_metadata=ds.node_metadata,
        config=SCMConfig(backend="neural", torch_epochs=40),
    )
    sim = WhatIfSimulator(scm)
    history = stream.data.tail(10)
    cfg = SimulationConfig(horizon_steps=20, n_rollouts=25, seed=7)

    baseline = sim.prepare_baseline(history, cfg)
    cached_res = sim.simulate_delta(
        history, "Actuator_X", delta_pct=-30.0, config=cfg, precomputed_baseline=baseline
    )
    uncached_res = sim.simulate_delta(history, "Actuator_X", delta_pct=-30.0, config=cfg)

    assert cached_res.risk_reduction == pytest.approx(uncached_res.risk_reduction, abs=1e-7)
    for var in sim.scm.variables:
        np.testing.assert_allclose(cached_res.baseline[var].mean, uncached_res.baseline[var].mean)
        np.testing.assert_allclose(
            cached_res.intervened[var].mean, uncached_res.intervened[var].mean
        )


def test_cmapss_discovery_completes_within_budget(tmp_path) -> None:
    import time

    from backend.db import DatabaseManager
    from backend.schemas import DatasetLoadRequest
    from backend.service import CausalTwinService

    db = DatabaseManager(
        duckdb_path=tmp_path / "telemetry.duckdb",
        sqlite_path=tmp_path / "meta.db",
    )
    db.initialize()
    try:
        service = CausalTwinService(db=db)
        start = time.perf_counter()
        run = service.load_dataset_run(
            DatasetLoadRequest(
                dataset_source="cmapss",
                scenario_name="FD001_turbofan",
                n_steps=300,
                seed=42,
                auto_discover=True,
            )
        )
        elapsed = time.perf_counter() - start
        assert run.status == "discovered"
        assert elapsed < 20.0
        graph = service.get_graph(run.run_id)
        assert len(graph.nodes) == 25
        assert len(graph.edges) > 0
    finally:
        db.close()
