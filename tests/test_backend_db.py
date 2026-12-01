"""Unit and integration tests for backend.schemas and backend.db."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from backend.db import DatabaseManager
from backend.schemas import (
    BenchmarkRunCreateRequest,
    DiscoveryRequest,
    ExplainRequest,
    InterventionRequest,
    RecommendRequest,
)
from causaltwin.benchmark_data import get_default_node_metadata


def test_pydantic_schema_bounds_validation() -> None:
    valid_sim = InterventionRequest(
        run_id="run-1",
        variable="Actuator_X",
        delta_pct=-30.0,
        horizon_steps=30,
        n_rollouts=100,
    )
    assert valid_sim.delta_pct == -30.0

    with pytest.raises(ValidationError):
        InterventionRequest(run_id="run-1", variable="Actuator_X", delta_pct=-95.0)
    with pytest.raises(ValidationError):
        InterventionRequest(run_id="run-1", variable="Actuator_X", delta_pct=250.0)
    with pytest.raises(ValidationError):
        InterventionRequest(run_id="run-1", variable="Actuator_X", delta_pct=-10.0, horizon_steps=2)
    with pytest.raises(ValidationError):
        InterventionRequest(run_id="run-1", variable="Actuator_X", delta_pct=-10.0, n_rollouts=5)

    with pytest.raises(ValidationError):
        BenchmarkRunCreateRequest(n_steps=5)
    with pytest.raises(ValidationError):
        DiscoveryRequest(run_id="run-1", alpha=1.2)
    with pytest.raises(ValidationError):
        RecommendRequest(run_id="run-1", safety_threshold=1.5)
    with pytest.raises(ValidationError):
        ExplainRequest(run_id="run-1", n_placebo_trials=0)


def test_database_manager_bulk_duckdb_and_sqlite_persistence(tmp_path: Path) -> None:
    duck_path = tmp_path / "telemetry.duckdb"
    sqlite_path = tmp_path / "meta.db"

    db = DatabaseManager(duckdb_path=duck_path, sqlite_path=sqlite_path)
    db.initialize()

    meta = get_default_node_metadata()
    run_id = "run-bulk-test"
    db.create_run(
        run_id=run_id,
        dataset_source="synthetic",
        scenario_name="valve_stiction",
        seed=42,
        status="created",
        target_var="Failure_Risk",
        node_metadata=meta,
    )

    # Generate 2,500 timestamps x 5 channels = 12,500 rows in DuckDB
    n_rows = 2500
    ts = np.arange(n_rows, dtype=float)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "Actuator_X": 50.0 + np.sin(ts / 20.0),
            "Feed_Rate": 100.0 + np.cos(ts / 30.0),
            "Machine_Temp": 65.0 + 0.01 * ts,
            "Symptom_Z": 2.2 + 0.002 * ts,
            "Failure_Risk": np.clip(0.1 + 0.0003 * ts, 0.0, 1.0),
        }
    )

    t0 = time.perf_counter()
    inserted_rows = db.insert_telemetry(run_id=run_id, telemetry=df, node_metadata=meta)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert inserted_rows == 12_500
    assert elapsed_ms < 200.0, f"Bulk DuckDB insert took {elapsed_ms:.1f}ms (expected < 200ms)"

    events = pd.DataFrame(
        {
            "timestamp": [10.5, 50.2, 120.8],
            "event_type": ["valve_stiction_alert", "pressure_spike", "valve_stiction_alert"],
            "severity": [0.4, 0.7, 0.9],
        }
    )
    assert db.insert_events(run_id=run_id, events=events) == 3

    # Windowed query verification
    windowed_df = db.query_telemetry(
        run_id=run_id,
        start_s=100.0,
        end_s=199.0,
        channels=["Actuator_X", "Failure_Risk"],
    )
    assert len(windowed_df) == 100
    assert list(windowed_df.columns) == ["timestamp", "Actuator_X", "Failure_Risk"]
    assert windowed_df["timestamp"].iloc[0] == pytest.approx(100.0)
    assert windowed_df["timestamp"].iloc[-1] == pytest.approx(199.0)

    agg_df = db.query_telemetry_windowed(
        run_id=run_id,
        bucket_seconds=100.0,
        start_s=0.0,
        end_s=499.0,
    )
    assert not agg_df.empty
    assert {"bucket_s", "channel", "avg_value", "min_value", "max_value"} <= set(agg_df.columns)

    queried_events = db.query_events(run_id=run_id, start_s=20.0, end_s=130.0)
    assert len(queried_events) == 2

    # SQLite graph & audit persistence
    graph_id = db.save_causal_graph(
        run_id=run_id,
        nodes=[{"id": "Actuator_X", "role": "actuator", "controllable": True, "tier": 0}],
        edges=[{"source": "Actuator_X", "target": "Machine_Temp", "lag": 1, "weight": 0.8}],
        metrics={"method_used": "native", "target_var": "Failure_Risk"},
    )
    db.update_run_status(run_id=run_id, status="discovered")

    audit_id = db.log_intervention_audit(
        run_id=run_id,
        variable="Actuator_X",
        delta_pct=-30.0,
        baseline_risk=0.82,
        predicted_risk=0.16,
        e_value=9.72,
        placebo_effect=0.002,
    )
    db.close()

    # Re-open and confirm durable persistence across sessions
    db2 = DatabaseManager(duckdb_path=duck_path, sqlite_path=sqlite_path)
    db2.initialize()
    try:
        run_row = db2.get_run(run_id)
        assert run_row is not None
        assert run_row["status"] == "discovered"

        graph_row = db2.get_latest_causal_graph(run_id)
        assert graph_row is not None
        assert graph_row["graph_id"] == graph_id
        assert graph_row["edges"][0]["source"] == "Actuator_X"

        audits = db2.list_intervention_audits(run_id)
        assert len(audits) == 1
        assert audits[0]["audit_id"] == audit_id
        assert audits[0]["e_value"] == pytest.approx(9.72)

        full_df = db2.query_telemetry(run_id=run_id)
        assert len(full_df) == n_rows
    finally:
        db2.close()
