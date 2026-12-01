"""API integration tests for simulate, recommend, explain, audits, and WebSocket stream."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app


def _make_client(tmp_path: Path, *, seed_default_run: bool = False) -> TestClient:
    settings = Settings(
        duckdb_path=tmp_path / "telemetry.duckdb",
        sqlite_path=tmp_path / "meta.db",
        seed_default_run=seed_default_run,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_simulate_recommend_explain_and_audits(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        run_resp = client.post(
            "/api/runs/benchmark",
            json={"scenario_name": "valve_stiction", "n_steps": 300, "seed": 42},
        )
        assert run_resp.status_code == 201
        run_id = run_resp.json()["run_id"]

        disc_resp = client.post(
            "/api/discover",
            json={"run_id": run_id, "max_lag": 2, "alpha": 0.05, "method": "native"},
        )
        assert disc_resp.status_code == 200

        # 1. Intervene on true causal root cause Actuator_X
        act_sim_resp = client.post(
            "/api/simulate",
            json={
                "run_id": run_id,
                "variable": "Actuator_X",
                "delta_pct": -30.0,
                "horizon_steps": 30,
                "n_rollouts": 100,
                "seed": 42,
            },
        )
        assert act_sim_resp.status_code == 200
        act_sim = act_sim_resp.json()
        assert act_sim["risk_reduction"] > 0.35
        assert act_sim["e_value"] >= 1.0 and math.isfinite(act_sim["e_value"])

        traj = act_sim["intervened_trajectory"]
        assert len(traj["steps"]) == 30
        for p05, mean, p95 in zip(traj["p05"], traj["mean"], traj["p95"], strict=True):
            assert p05 <= mean <= p95

        # 2. Intervene on downstream symptom Symptom_Z -> ~0% risk reduction
        sym_sim_resp = client.post(
            "/api/simulate",
            json={
                "run_id": run_id,
                "variable": "Symptom_Z",
                "delta_pct": -30.0,
                "horizon_steps": 30,
                "n_rollouts": 100,
                "seed": 42,
            },
        )
        assert sym_sim_resp.status_code == 200
        sym_sim = sym_sim_resp.json()
        assert sym_sim["risk_reduction"] == pytest.approx(0.0, abs=0.03)
        mutilated = [tuple(e) for e in sym_sim["mutilated_edges_removed"]]
        assert ("Machine_Temp", "Symptom_Z") in mutilated

        # 3. Validation & error handling
        bad_bounds = client.post(
            "/api/simulate",
            json={"run_id": run_id, "variable": "Actuator_X", "delta_pct": -150.0},
        )
        assert bad_bounds.status_code == 422

        bad_var = client.post(
            "/api/simulate",
            json={"run_id": run_id, "variable": "Unknown_Var", "delta_pct": -10.0},
        )
        assert bad_var.status_code == 422

        missing_run = client.post(
            "/api/simulate",
            json={"run_id": "missing-run", "variable": "Actuator_X", "delta_pct": -10.0},
        )
        assert missing_run.status_code == 404
        assert client.post("/api/recommend", json={"run_id": "missing-run"}).status_code == 404
        assert client.post("/api/explain", json={"run_id": "missing-run"}).status_code == 404
        assert client.get("/api/audits/missing-run").status_code == 404

        # Auto-discover fallback when /api/simulate is called directly on a fresh run
        fresh_run = client.post(
            "/api/runs/benchmark",
            json={"scenario_name": "fresh", "n_steps": 120, "dt_seconds": 2.0, "seed": 7},
        ).json()
        auto_sim = client.post(
            "/api/simulate",
            json={
                "run_id": fresh_run["run_id"],
                "variable": "Actuator_X",
                "delta_pct": -25.0,
                "horizon_steps": 15,
                "n_rollouts": 20,
            },
        )
        assert auto_sim.status_code == 200

        # 4. Minimal actionable recourse
        rec_resp = client.post(
            "/api/recommend",
            json={
                "run_id": run_id,
                "safety_threshold": 0.20,
                "horizon_steps": 30,
                "n_rollouts": 80,
                "seed": 42,
            },
        )
        assert rec_resp.status_code == 200
        rec = rec_resp.json()
        assert rec["feasible"] is True
        assert rec["variable"] == "Actuator_X"
        assert rec["predicted_risk"] < 0.20
        assert len(rec["evaluated_candidates"]) >= 1

        # 5. Explanation & falsification/refutation audit
        exp_resp = client.post(
            "/api/explain",
            json={
                "run_id": run_id,
                "safety_threshold": 0.20,
                "horizon_steps": 30,
                "n_placebo_trials": 3,
                "n_sensitivity_trials": 10,
                "seed": 42,
            },
        )
        assert exp_resp.status_code == 200
        exp = exp_resp.json()
        assert exp["root_cause_variable"] == "Actuator_X"
        assert exp["placebo_passed"] is True
        assert exp["placebo_effect"] < 0.05
        assert exp["confounder_passed"] is True
        assert math.isfinite(exp["e_value"]) and exp["e_value"] >= 1.0
        assert exp["all_checks_passed"] is True
        assert any(s["variable"] == "Symptom_Z" for s in exp["spurious_correlates"])

        # 6. Persisted audit log entries
        audits_resp = client.get(f"/api/audits/{run_id}")
        assert audits_resp.status_code == 200
        audits = audits_resp.json()
        assert len(audits) >= 3
        assert any(a["placebo_effect"] is not None for a in audits)


def test_websocket_telemetry_stream_and_startup_default_seed(tmp_path: Path) -> None:
    with _make_client(tmp_path, seed_default_run=True) as client:
        # Startup auto-seeded run is immediately discoverable & queryable
        runs = client.get("/api/runs").json()
        assert any(r["run_id"] == "demo-valve-stiction" for r in runs)

        graph_resp = client.get("/api/graph/demo-valve-stiction")
        assert graph_resp.status_code == 200

        frames: list[dict] = []
        with client.websocket_connect(
            "/ws/stream/demo-valve-stiction?interval_ms=0&max_frames=10&step_size=5"
        ) as ws:
            while True:
                msg = ws.receive_json()
                if msg["type"] == "stream_complete":
                    assert msg["frames_sent"] == 10
                    break
                frames.append(msg)

        assert len(frames) == 10
        assert frames[0]["index"] == 0
        assert frames[1]["index"] == 5
        assert "Actuator_X" in frames[0]["values"]

        with client.websocket_connect("/ws/stream/nonexistent-run") as ws_err:
            err_msg = ws_err.receive_json()
            assert err_msg["type"] == "error"
