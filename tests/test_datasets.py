"""Unit tests for causaltwin.datasets benchmark and custom loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from causaltwin.datasets import (
    get_dataset_catalog,
    load_cmapss_dataset,
    load_custom_csv,
    load_custom_json,
    load_dataset,
    load_swat_dataset,
    load_tep_dataset,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_tep_loader_parses_53_channels_and_zero_nan() -> None:
    ds = load_tep_dataset(csv_path=FIXTURES / "tep_sample.csv")

    assert ds.dataset_source == "tep"
    assert not ds.telemetry.isna().any().any()
    assert "Failure_Risk" in ds.telemetry.columns
    for i in range(1, 42):
        assert f"XMEAS_{i}" in ds.telemetry.columns
    for j in range(1, 13):
        assert f"XMV_{j}" in ds.telemetry.columns

    # XMV_1..11 controllable actuators; XMV_12 is constant in fixture -> non-controllable
    assert ds.node_metadata["XMV_10"].controllable is True
    assert ds.node_metadata["XMV_10"].role == "actuator"
    assert ds.node_metadata["XMV_12"].controllable is False
    assert ds.node_metadata["XMEAS_9"].controllable is False
    assert ds.node_metadata["XMEAS_9"].role == "state"
    assert ds.node_metadata["XMEAS_25"].role == "symptom"
    assert ds.node_metadata["Failure_Risk"].role == "failure"
    assert not ds.events.empty


def test_cmapss_loader_parses_21_sensors_and_rul_hazard() -> None:
    ds = load_cmapss_dataset(csv_path=FIXTURES / "cmapss_sample.csv")

    assert ds.dataset_source == "cmapss"
    assert not ds.telemetry.isna().any().any()
    for s in range(1, 22):
        assert f"sensor_{s}" in ds.telemetry.columns

    assert ds.node_metadata["op_setting_1"].controllable is True
    assert ds.node_metadata["op_setting_3"].controllable is False  # constant in fixture
    assert ds.node_metadata["sensor_4"].controllable is False
    assert ds.telemetry["Failure_Risk"].iloc[-1] > ds.telemetry["Failure_Risk"].iloc[0]
    assert 0.0 <= ds.telemetry["Failure_Risk"].min()
    assert ds.telemetry["Failure_Risk"].max() <= 1.0


def test_swat_loader_parses_51_tags_and_attack_events() -> None:
    ds = load_swat_dataset(csv_path=FIXTURES / "swat_sample.csv")

    assert ds.dataset_source == "swat"
    assert not ds.telemetry.isna().any().any()
    tag_cols = [c for c in ds.telemetry.columns if c not in {"timestamp", "Failure_Risk"}]
    assert len(tag_cols) == 51
    assert ds.node_metadata["MV101"].controllable is True
    assert ds.node_metadata["MV101"].role == "actuator"
    assert ds.node_metadata["LIT101"].controllable is False
    assert ds.node_metadata["LIT101"].role == "state"
    assert ds.node_metadata["AIT201"].role == "symptom"
    assert not ds.events.empty
    assert ds.telemetry["Failure_Risk"].iloc[-1] > ds.telemetry["Failure_Risk"].iloc[0]


def test_custom_csv_and_json_loaders_and_catalog() -> None:
    ds_csv = load_custom_csv(
        FIXTURES / "custom_sample.csv",
        scenario_name="pump_test",
        column_roles={
            "Pump_Speed": "actuator",
            "Bearing_Temp": "state",
            "Vibration_Alarm": "symptom",
            "Failure_Risk": "failure",
        },
    )
    assert not ds_csv.telemetry.isna().any().any()
    assert ds_csv.node_metadata["Pump_Speed"].controllable is True
    assert ds_csv.node_metadata["Vibration_Alarm"].controllable is False
    assert ds_csv.node_metadata["Failure_Risk"].role == "failure"

    json_bytes = (
        b'[{"timestamp": 0, "Valve_A": 10.0, "Temp_B": 60.0},'
        b' {"timestamp": 1, "Valve_A": 12.0, "Temp_B": 65.0}]'
    )
    ds_json = load_custom_json(json_bytes, scenario_name="json_test")
    assert not ds_json.telemetry.isna().any().any()
    assert "Failure_Risk" in ds_json.telemetry.columns
    assert ds_json.node_metadata["Valve_A"].controllable is True

    catalog = get_dataset_catalog()
    ids = {item["dataset_id"] for item in catalog}
    assert {"synthetic", "tep", "cmapss", "swat"} <= ids

    # Built-in fallback generators work without external CSVs
    for src in ("synthetic", "tep", "cmapss", "swat"):
        built = load_dataset(src, n_steps=60, seed=42)
        assert len(built.telemetry) == 60
        assert not built.telemetry.isna().any().any()

    with pytest.raises(ValueError):
        load_dataset("unknown_source")
