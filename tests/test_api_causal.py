"""API integration tests for FastAPI telemetry, dataset, and causal discovery routers."""

from __future__ import annotations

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


def test_health_and_dataset_catalog(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["duckdb_connected"] is True
        assert body["sqlite_connected"] is True

        datasets = client.get("/api/datasets")
        assert datasets.status_code == 200
        ids = {d["dataset_id"] for d in datasets.json()}
        assert {"synthetic", "tep", "cmapss", "swat"} <= ids


def test_benchmark_run_telemetry_and_discover_graph_roundtrip(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        create_resp = client.post(
            "/api/runs/benchmark",
            json={"scenario_name": "valve_stiction", "n_steps": 300, "seed": 42},
        )
        assert create_resp.status_code == 201
        run = create_resp.json()
        run_id = run["run_id"]
        assert run["dataset_source"] == "synthetic"
        assert run["status"] == "created"
        assert run["n_points"] == 300

        # Graph is not discovered yet -> 404
        missing_graph = client.get(f"/api/graph/{run_id}")
        assert missing_graph.status_code == 404

        # List & get runs
        runs_resp = client.get("/api/runs")
        assert runs_resp.status_code == 200
        assert any(r["run_id"] == run_id for r in runs_resp.json())

        single_resp = client.get(f"/api/runs/{run_id}")
        assert single_resp.status_code == 200
        assert single_resp.json()["run_id"] == run_id

        # Query windowed telemetry
        tel_resp = client.get(
            f"/api/telemetry/{run_id}",
            params={"start_s": 10.0, "end_s": 59.0, "channels": "Actuator_X,Failure_Risk"},
        )
        assert tel_resp.status_code == 200
        tel = tel_resp.json()
        assert tel["total_points"] == 50
        assert tel["channels"] == ["Actuator_X", "Failure_Risk"]
        assert len(tel["points"]) == 50

        # Run causal discovery
        disc_resp = client.post(
            "/api/discover",
            json={"run_id": run_id, "max_lag": 2, "alpha": 0.05, "method": "native"},
        )
        assert disc_resp.status_code == 200
        graph = disc_resp.json()
        assert graph["run_id"] == run_id
        assert graph["is_dag"] is True
        assert len(graph["edges"]) >= 3

        by_var = {m["variable"]: m for m in graph["correlation_vs_intervention"]}
        assert by_var["Actuator_X"]["interventional_risk_reduction"] > 0.30
        assert by_var["Symptom_Z"]["interventional_risk_reduction"] == pytest.approx(0.0, abs=0.03)

        # Fetch persisted graph via GET
        get_graph = client.get(f"/api/graph/{run_id}")
        assert get_graph.status_code == 200
        assert get_graph.json()["graph_id"] == graph["graph_id"]

    # Re-instantiate app on same DB files to verify cold-start rehydration & SCM recovery
    with _make_client(tmp_path) as client2:
        persisted = client2.get(f"/api/graph/{run_id}")
        assert persisted.status_code == 200
        assert persisted.json()["graph_id"] == graph["graph_id"]

        sim_after_restart = client2.post(
            "/api/simulate",
            json={
                "run_id": run_id,
                "variable": "Actuator_X",
                "delta_pct": -30.0,
                "horizon_steps": 15,
                "n_rollouts": 30,
            },
        )
        assert sim_after_restart.status_code == 200
        assert sim_after_restart.json()["risk_reduction"] > 0.30

        docs_resp = client2.get("/docs")
        assert docs_resp.status_code == 200
        openapi_resp = client2.get("/openapi.json")
        assert openapi_resp.status_code == 200
        assert "/api/simulate" in openapi_resp.json()["paths"]


def test_dataset_load_and_custom_csv_upload_and_404_handling(tmp_path: Path) -> None:
    fixture_csv = Path(__file__).parent / "fixtures" / "custom_sample.csv"

    with _make_client(tmp_path) as client:
        load_resp = client.post(
            "/api/runs/load",
            json={
                "dataset_source": "cmapss",
                "scenario_name": "FD001_turbofan",
                "n_steps": 100,
                "seed": 42,
            },
        )
        assert load_resp.status_code == 201
        cmapss_run = load_resp.json()
        assert cmapss_run["dataset_source"] == "cmapss"
        assert cmapss_run["n_points"] == 100

        with fixture_csv.open("rb") as fh:
            upload_resp = client.post(
                "/api/runs/upload",
                files={"file": ("custom_sample.csv", fh, "text/csv")},
                data={
                    "scenario_name": "pump_upload",
                    "target_var": "Failure_Risk",
                    "column_roles_json": '{"Pump_Speed": "actuator", "Vibration_Alarm": "symptom"}',
                },
            )
        assert upload_resp.status_code == 201
        up_run = upload_resp.json()
        assert up_run["dataset_source"] == "upload"
        assert up_run["scenario_name"] == "pump_upload"

        # Upload JSON file
        json_bytes = (
            b'[{"timestamp": 0, "Actuator_A": 40.0, "Temp_B": 60.0, "Failure_Risk": 0.1},'
            b' {"timestamp": 1, "Actuator_A": 55.0, "Temp_B": 72.0, "Failure_Risk": 0.4}]'
        )
        up_json_resp = client.post(
            "/api/runs/upload",
            files={"file": ("telemetry.json", json_bytes, "application/json")},
            data={"scenario_name": "json_upload"},
        )
        assert up_json_resp.status_code == 201

        # High-dimensional TEP discovery (>15 channels branch)
        tep_resp = client.post(
            "/api/runs/load",
            json={
                "dataset_source": "tep",
                "scenario_name": "idv4_cooling_water",
                "n_steps": 120,
                "seed": 42,
                "auto_discover": True,
            },
        )
        assert tep_resp.status_code == 201
        tep_graph = client.get(f"/api/graph/{tep_resp.json()['run_id']}")
        assert tep_graph.status_code == 200
        assert len(tep_graph.json()["correlation_vs_intervention"]) == 15

        # Error handling
        assert client.get("/api/runs/nonexistent-id").status_code == 404
        assert client.get("/api/telemetry/nonexistent-id").status_code == 404
        assert client.post("/api/discover", json={"run_id": "missing"}).status_code == 404
        assert (
            client.post(
                "/api/runs/load",
                json={"dataset_source": "tep", "fixture_path": "missing.csv"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs/load",
                json={"dataset_source": "tep", "fixture_path": "../../SPEC.md"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs/load",
                json={"dataset_source": "tep", "fixture_path": str(fixture_csv.resolve())},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/runs/upload",
                files={"file": ("empty.csv", b"", "text/csv")},
            ).status_code
            == 422
        )

        # Oversized upload returns 413
        small_limit_settings = Settings(
            duckdb_path=tmp_path / "limit.duckdb",
            sqlite_path=tmp_path / "limit.db",
            seed_default_run=False,
            max_upload_bytes=64,
        )
        with TestClient(create_app(settings=small_limit_settings)) as limit_client:
            oversized = b"timestamp,Actuator_X\n" + b"1,50.0\n" * 20
            resp_413 = limit_client.post(
                "/api/runs/upload",
                files={"file": ("big.csv", oversized, "text/csv")},
            )
            assert resp_413.status_code == 413
        assert (
            client.post(
                "/api/runs/upload",
                files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")},
                data={"column_roles_json": "not-valid-json"},
            ).status_code
            == 422
        )
