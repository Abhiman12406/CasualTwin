"""Benchmark dataset connectors (TEP, NASA C-MAPSS, SWaT) and custom CSV/JSON loaders."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from causaltwin.benchmark_data import (
    BenchmarkDataset,
    NodeMetadata,
    generate_benchmark_dataset,
)

SWAT_STAGE_TAGS: dict[int, tuple[str, ...]] = {
    1: ("FIT101", "LIT101", "MV101", "P101", "P102"),
    2: (
        "AIT201",
        "AIT202",
        "AIT203",
        "FIT201",
        "MV201",
        "P201",
        "P202",
        "P203",
        "P204",
        "P205",
        "P206",
    ),
    3: (
        "DPIT301",
        "FIT301",
        "LIT301",
        "MV301",
        "MV302",
        "MV303",
        "MV304",
        "P301",
        "P302",
    ),
    4: ("AIT401", "AIT402", "FIT401", "LIT401", "P401", "P402", "P403", "P404", "UV401"),
    5: (
        "AIT501",
        "AIT502",
        "AIT503",
        "AIT504",
        "FIT501",
        "FIT502",
        "FIT503",
        "FIT504",
        "P501",
        "P502",
        "PIT501",
        "PIT502",
        "PIT503",
    ),
    6: ("FIT601", "P601", "P602", "P603"),
}

SWAT_ALL_TAGS: tuple[str, ...] = tuple(
    tag for stage in sorted(SWAT_STAGE_TAGS) for tag in SWAT_STAGE_TAGS[stage]
)

CMAPSS_SENSOR_COUNT = 21
TEP_XMEAS_COUNT = 41
TEP_XMV_COUNT = 12


@dataclass
class LoadedDataset:
    """Normalized telemetry, discrete events, and causal node metadata from a dataset connector."""

    dataset_source: str
    scenario_name: str
    telemetry: pd.DataFrame
    events: pd.DataFrame
    node_metadata: dict[str, NodeMetadata]
    target_var: str = "Failure_Risk"
    ground_truth_dag: nx.DiGraph | None = None
    description: str = ""


def _clean_numeric_frame(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Coerce numeric columns and interpolate/fill missing values with zero NaN propagation."""
    cleaned = df.copy()
    for col in numeric_cols:
        series = pd.to_numeric(cleaned[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        series = series.interpolate(method="linear", limit_direction="both").ffill().bfill()
        cleaned[col] = series.fillna(0.0).astype(float)
    return cleaned


def _bounds_from_series(series: pd.Series, pad_frac: float = 0.25) -> tuple[float, float]:
    """Compute safe actuator bounds from observed range with padding."""
    lo = float(series.min())
    hi = float(series.max())
    span = max(hi - lo, abs(hi) * 0.2, 1.0)
    return (round(lo - pad_frac * span, 4), round(hi + pad_frac * span, 4))


def _extract_timestamps(df: pd.DataFrame, timestamp_col: str | None = None) -> np.ndarray:
    """Extract monotonically increasing float timestamps (seconds) from a DataFrame."""
    candidates = [timestamp_col] if timestamp_col else []
    candidates.extend(["timestamp", "timestamp_s", "Timestamp", "time", "cycle", "sample"])
    for col in candidates:
        if col and col in df.columns:
            raw = df[col]
            if pd.api.types.is_numeric_dtype(raw):
                vals = pd.to_numeric(raw, errors="coerce").interpolate().ffill().bfill().fillna(0.0)
                arr = vals.to_numpy(dtype=float)
                return arr - arr[0] if len(arr) > 0 else arr
            parsed = pd.to_datetime(raw, errors="coerce", format="mixed")
            if not parsed.isna().all():
                parsed = parsed.ffill().bfill()
                secs = (parsed - parsed.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
                return secs
    return np.arange(len(df), dtype=float)


def _threshold_events(
    timestamps: np.ndarray,
    signal: np.ndarray,
    threshold: float,
    event_type: str,
) -> pd.DataFrame:
    """Create discrete point-process events whenever ``signal`` exceeds ``threshold``."""
    rows: list[dict[str, float | str]] = []
    was_high = False
    for idx, val in enumerate(signal):
        is_high = bool(val >= threshold)
        if is_high and not was_high:
            rows.append(
                {
                    "timestamp": float(timestamps[idx]),
                    "event_type": event_type,
                    "severity": float(np.clip(val, 0.2, 1.0)),
                }
            )
        was_high = is_high
    return pd.DataFrame(rows, columns=["timestamp", "event_type", "severity"])


def _normalize_tep_column(col: str) -> str:
    """Normalize TEP variants like ``XMEAS(1)`` or ``xmeas_1`` to ``XMEAS_1`` / ``XMV_1``."""
    stripped = col.strip()
    m_meas = re.fullmatch(r"xmeas[\s_\-(]*(\d{1,2})\)?", stripped, flags=re.IGNORECASE)
    if m_meas:
        return f"XMEAS_{int(m_meas.group(1))}"
    m_xmv = re.fullmatch(r"xmv[\s_\-(]*(\d{1,2})\)?", stripped, flags=re.IGNORECASE)
    if m_xmv:
        return f"XMV_{int(m_xmv.group(1))}"
    return stripped


def load_tep_dataset(
    csv_path: str | Path | None = None,
    scenario_name: str = "idv4_cooling_water",
    n_steps: int = 300,
    seed: int = 42,
) -> LoadedDataset:
    """Load Tennessee Eastman Process (TEP) 53-channel telemetry from CSV/Parquet or fallback.

    Maps manipulated variables (``XMV_1..12``) to tier-0 actuators (marking constant
    ``XMV_12`` agitator speed non-controllable when invariant) and ``XMEAS_1..41``
    to process states (tier 1) and composition/downstream symptoms (tier 2).
    """
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"TEP dataset file not found: {path}")
        if path.suffix.lower() == ".parquet":
            raw_df = pd.read_parquet(path)
        else:
            raw_df = pd.read_csv(path)
        if raw_df.empty:
            raise ValueError("TEP CSV file is empty.")

        raw_df = raw_df.rename(columns={c: _normalize_tep_column(c) for c in raw_df.columns})
        timestamps = _extract_timestamps(raw_df)

        xmeas_cols = [f"XMEAS_{i}" for i in range(1, TEP_XMEAS_COUNT + 1) if f"XMEAS_{i}" in raw_df]
        xmv_cols = [f"XMV_{j}" for j in range(1, TEP_XMV_COUNT + 1) if f"XMV_{j}" in raw_df]
        channel_cols = xmeas_cols + xmv_cols
        if not channel_cols:
            raise ValueError("TEP file does not contain recognized XMEAS_* or XMV_* columns.")

        cleaned = _clean_numeric_frame(raw_df, channel_cols)
        out = pd.DataFrame({"timestamp": timestamps})
        for col in channel_cols:
            out[col] = cleaned[col].to_numpy(dtype=float)

        if "Failure_Risk" in raw_df.columns:
            risk_series = pd.to_numeric(raw_df["Failure_Risk"], errors="coerce").ffill().bfill()
            out["Failure_Risk"] = np.clip(risk_series.fillna(0.1).to_numpy(dtype=float), 0.01, 0.99)
        elif "faultNumber" in raw_df.columns or "fault" in raw_df.columns:
            fault_col = "faultNumber" if "faultNumber" in raw_df.columns else "fault"
            fault_arr = (
                pd.to_numeric(raw_df[fault_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            )
            fault_active = (fault_arr > 0).astype(float)
            temp_col = "XMEAS_9" if "XMEAS_9" in out.columns else channel_cols[0]
            t_arr = out[temp_col].to_numpy(dtype=float)
            t_base = float(np.median(t_arr[: max(5, len(t_arr) // 3)]))
            t_scale = max(float(np.std(t_arr)), 1.0)
            z = (t_arr - t_base) / t_scale
            raw_risk = 1.0 / (1.0 + np.exp(-(1.8 * fault_active + 0.8 * z - 1.4)))
            out["Failure_Risk"] = np.clip(raw_risk, 0.02, 0.98)
        else:
            ref_col = "XMEAS_9" if "XMEAS_9" in out.columns else channel_cols[0]
            ref_arr = out[ref_col].to_numpy(dtype=float)
            base = float(np.median(ref_arr[: max(5, len(ref_arr) // 3)]))
            scale = max(float(np.std(ref_arr)), 1e-3)
            z = (ref_arr - base) / scale
            out["Failure_Risk"] = np.clip(1.0 / (1.0 + np.exp(-(1.2 * z - 1.2))), 0.02, 0.98)

        events = _threshold_events(
            timestamps,
            out["Failure_Risk"].to_numpy(dtype=float),
            threshold=0.65,
            event_type="tep_fault_alert",
        )
    else:
        out, events = _generate_tep_fallback(
            scenario_name=scenario_name,
            n_steps=n_steps,
            seed=seed,
        )

    node_metadata: dict[str, NodeMetadata] = {}
    for col in out.columns:
        if col == "timestamp":
            continue
        if col == "Failure_Risk":
            node_metadata[col] = NodeMetadata(
                name=col,
                role="failure",
                controllable=False,
                tier=3,
                unit="prob",
            )
        elif col.startswith("XMV_"):
            std_val = float(out[col].std())
            is_ctrl = std_val > 1e-8
            node_metadata[col] = NodeMetadata(
                name=col,
                role="actuator",
                controllable=is_ctrl,
                tier=0,
                unit="%",
                bounds=_bounds_from_series(out[col]) if is_ctrl else None,
            )
        elif col.startswith("XMEAS_"):
            idx = int(col.split("_")[1])
            role = "state" if idx <= 22 else "symptom"
            tier = 1 if idx <= 22 else 2
            node_metadata[col] = NodeMetadata(
                name=col,
                role=role,
                controllable=False,
                tier=tier,
                unit="mol%" if idx >= 23 else "proc",
            )

    dag = nx.DiGraph(
        [
            ("XMV_10", "XMEAS_9"),
            ("XMV_1", "XMEAS_7"),
            ("XMEAS_9", "Failure_Risk"),
            ("XMEAS_7", "Failure_Risk"),
            ("XMEAS_9", "XMEAS_25"),
        ]
    )
    return LoadedDataset(
        dataset_source="tep",
        scenario_name=scenario_name,
        telemetry=out,
        events=events,
        node_metadata=node_metadata,
        target_var="Failure_Risk",
        ground_truth_dag=dag if all(n in out.columns for n in dag.nodes) else None,
        description="Tennessee Eastman Process (53 channels: XMEAS 1-41 + XMV 1-12)",
    )


def _generate_tep_fallback(
    scenario_name: str,
    n_steps: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic 53-channel TEP fault trajectory for local sandbox execution."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=float)
    ramp = np.clip((t - int(0.45 * n_steps)) / max(1.0, 0.55 * n_steps), 0.0, 1.0)

    data: dict[str, np.ndarray] = {"timestamp": t}
    for i in range(1, TEP_XMEAS_COUNT + 1):
        data[f"XMEAS_{i}"] = (
            45.0 + 0.5 * i + 1.2 * np.sin(t / (9.0 + i * 0.7)) + rng.normal(0.0, 0.35, size=n_steps)
        )
    for j in range(1, TEP_XMV_COUNT):
        data[f"XMV_{j}"] = (
            50.0 + 0.4 * j + 2.5 * np.cos(t / (7.0 + j * 1.1)) + rng.normal(0.0, 0.5, size=n_steps)
        )
    # Canonical constant agitator speed XMV_12
    data["XMV_12"] = np.full(n_steps, 100.0)

    # Cooling water valve fault (IDV4) or feed valve excursion (IDV1)
    xmv10 = np.clip(52.0 - 24.0 * ramp + rng.normal(0.0, 0.6, size=n_steps), 15.0, 90.0)
    xmv1 = np.clip(63.0 + 3.0 * np.sin(t / 12.0) + rng.normal(0.0, 0.5, size=n_steps), 20.0, 95.0)
    data["XMV_10"] = xmv10
    data["XMV_1"] = xmv1

    temp = np.zeros(n_steps, dtype=float)
    temp[0] = 120.0
    for k in range(1, n_steps):
        target = 120.0 + 0.72 * (52.0 - xmv10[k - 1]) + 0.12 * (xmv1[k - 1] - 63.0)
        temp[k] = 0.65 * temp[k - 1] + 0.35 * target + rng.normal(0.0, 0.35)
    data["XMEAS_9"] = temp

    pressure = np.zeros(n_steps, dtype=float)
    pressure[0] = 2705.0
    for k in range(1, n_steps):
        pressure[k] = (
            2705.0 + 6.5 * (temp[k - 1] - 120.0) + 2.0 * (xmv1[k - 1] - 63.0) + rng.normal(0.0, 2.5)
        )
    data["XMEAS_7"] = pressure

    # Downstream composition symptoms
    for sym_idx in range(23, 30):
        data[f"XMEAS_{sym_idx}"] = (
            18.0 + 0.25 * (temp - 120.0) + rng.normal(0.0, 0.18, size=n_steps)
        )

    logits = 0.24 * (temp - 130.0)
    risk = np.clip(1.0 / (1.0 + np.exp(-logits)), 0.01, 0.99)
    data["Failure_Risk"] = risk

    df = pd.DataFrame(data)
    events = _threshold_events(t, risk, threshold=0.65, event_type=f"tep_{scenario_name}_alert")
    return df, events


def load_cmapss_dataset(
    csv_path: str | Path | None = None,
    scenario_name: str = "FD001_turbofan",
    unit_id: int = 1,
    n_steps: int = 200,
    seed: int = 42,
) -> LoadedDataset:
    """Load NASA C-MAPSS turbofan degradation telemetry (21 sensors + RUL failure hazard)."""
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"C-MAPSS dataset file not found: {path}")

        if path.suffix.lower() == ".txt":
            col_names = ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"] + [
                f"sensor_{i}" for i in range(1, CMAPSS_SENSOR_COUNT + 1)
            ]
            raw_df = pd.read_csv(path, sep=r"\s+", header=None, names=col_names)
        else:
            raw_df = pd.read_csv(path)
        if raw_df.empty:
            raise ValueError("C-MAPSS file is empty.")

        rename_map = {f"s{i}": f"sensor_{i}" for i in range(1, CMAPSS_SENSOR_COUNT + 1)}
        raw_df = raw_df.rename(columns=rename_map)

        if "unit_id" in raw_df.columns:
            units = raw_df["unit_id"].dropna().unique()
            chosen_unit = unit_id if unit_id in units else units[0]
            raw_df = raw_df[raw_df["unit_id"] == chosen_unit].reset_index(drop=True)

        if "cycle" in raw_df.columns:
            raw_df = raw_df.sort_values("cycle").reset_index(drop=True)
            timestamps = raw_df["cycle"].to_numpy(dtype=float) - float(raw_df["cycle"].iloc[0])
        else:
            timestamps = _extract_timestamps(raw_df)

        op_cols = [c for c in ["op_setting_1", "op_setting_2", "op_setting_3"] if c in raw_df]
        sensor_cols = [
            f"sensor_{i}" for i in range(1, CMAPSS_SENSOR_COUNT + 1) if f"sensor_{i}" in raw_df
        ]
        channel_cols = op_cols + sensor_cols
        if not sensor_cols:
            raise ValueError("C-MAPSS file does not contain sensor_1..21 columns.")

        cleaned = _clean_numeric_frame(raw_df, channel_cols)
        out = pd.DataFrame({"timestamp": timestamps})
        for col in channel_cols:
            out[col] = cleaned[col].to_numpy(dtype=float)

        if "RUL" in raw_df.columns:
            rul = pd.to_numeric(raw_df["RUL"], errors="coerce").interpolate().ffill().bfill()
            rul_arr = rul.fillna(0.0).to_numpy(dtype=float)
        elif "cycle" in raw_df.columns:
            cycles = raw_df["cycle"].to_numpy(dtype=float)
            rul_arr = np.maximum(0.0, float(np.max(cycles)) - cycles)
        else:
            rul_arr = np.arange(len(out) - 1, -1, -1, dtype=float)

        risk = 1.0 / (1.0 + np.exp((rul_arr - 20.0) / 7.0))
        out["Failure_Risk"] = np.clip(risk, 0.01, 0.99)
        events = _threshold_events(
            timestamps, out["Failure_Risk"].to_numpy(dtype=float), 0.70, "rul_critical_warning"
        )
    else:
        out, events = _generate_cmapss_fallback(n_steps=n_steps, seed=seed)

    node_metadata: dict[str, NodeMetadata] = {}
    for col in out.columns:
        if col == "timestamp":
            continue
        if col == "Failure_Risk":
            node_metadata[col] = NodeMetadata(
                name=col,
                role="failure",
                controllable=False,
                tier=3,
                unit="prob",
            )
        elif col.startswith("op_setting_"):
            is_ctrl = float(out[col].std()) > 1e-8
            node_metadata[col] = NodeMetadata(
                name=col,
                role="actuator",
                controllable=is_ctrl,
                tier=0,
                unit="setting",
                bounds=_bounds_from_series(out[col]) if is_ctrl else None,
            )
        elif col.startswith("sensor_"):
            idx = int(col.split("_")[1])
            is_symptom = idx >= 15
            node_metadata[col] = NodeMetadata(
                name=col,
                role="symptom" if is_symptom else "state",
                controllable=False,
                tier=2 if is_symptom else 1,
                unit="degR/psi",
            )

    dag = nx.DiGraph(
        [
            ("op_setting_1", "sensor_4"),
            ("op_setting_2", "sensor_4"),
            ("sensor_4", "Failure_Risk"),
            ("sensor_4", "sensor_15"),
        ]
    )
    return LoadedDataset(
        dataset_source="cmapss",
        scenario_name=scenario_name,
        telemetry=out,
        events=events,
        node_metadata=node_metadata,
        target_var="Failure_Risk",
        ground_truth_dag=dag if all(n in out.columns for n in dag.nodes) else None,
        description="NASA C-MAPSS Turbofan Degradation (21 sensors + operational settings + RUL)",
    )


def _generate_cmapss_fallback(n_steps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic C-MAPSS FD001 turbofan run-to-failure telemetry."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=float)
    ramp = np.clip((t - int(0.45 * n_steps)) / max(1.0, 0.55 * n_steps), 0.0, 1.0)

    op1 = np.clip(20.0 + 18.0 * ramp + rng.normal(0.0, 0.4, size=n_steps), 5.0, 45.0)
    op2 = np.clip(0.84 + 0.02 * np.sin(t / 14.0) + rng.normal(0.0, 0.005, size=n_steps), 0.7, 0.9)
    op3 = np.full(n_steps, 100.0)  # FD001 TRA constant

    data: dict[str, np.ndarray] = {
        "timestamp": t,
        "op_setting_1": op1,
        "op_setting_2": op2,
        "op_setting_3": op3,
    }
    for s in range(1, CMAPSS_SENSOR_COUNT + 1):
        data[f"sensor_{s}"] = 500.0 + 8.0 * s + rng.normal(0.0, 0.4, size=n_steps)

    s4 = np.zeros(n_steps, dtype=float)
    s4[0] = 1400.0
    for k in range(1, n_steps):
        target = 1400.0 + 2.2 * (op1[k - 1] - 20.0) + 120.0 * (op2[k - 1] - 0.84)
        s4[k] = 0.65 * s4[k - 1] + 0.35 * target + rng.normal(0.0, 0.6)
    data["sensor_4"] = s4
    data["sensor_11"] = 47.0 + 0.04 * (s4 - 1400.0) + rng.normal(0.0, 0.1, size=n_steps)
    data["sensor_15"] = 8.4 + 0.015 * (s4 - 1400.0) + rng.normal(0.0, 0.03, size=n_steps)

    logits = 0.15 * (s4 - 1425.0)
    risk = np.clip(1.0 / (1.0 + np.exp(-logits)), 0.01, 0.99)
    data["Failure_Risk"] = risk

    df = pd.DataFrame(data)
    events = _threshold_events(t, risk, threshold=0.70, event_type="turbofan_egt_warning")
    return df, events


def load_swat_dataset(
    csv_path: str | Path | None = None,
    scenario_name: str = "p1_tank_overflow_attack",
    n_steps: int = 300,
    seed: int = 42,
) -> LoadedDataset:
    """Load Secure Water Treatment (SWaT) 51-tag sensor/actuator telemetry across P1-P6."""
    if csv_path is not None:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"SWaT dataset file not found: {path}")
        raw_df = pd.read_csv(path)
        raw_df.columns = [c.strip() for c in raw_df.columns]
        if raw_df.empty:
            raise ValueError("SWaT CSV file is empty.")

        timestamps = _extract_timestamps(raw_df)
        tag_cols = [tag for tag in SWAT_ALL_TAGS if tag in raw_df.columns]
        if not tag_cols:
            tag_cols = [
                c
                for c in raw_df.columns
                if c not in {"timestamp", "Timestamp", "Normal/Attack"}
                and pd.api.types.is_numeric_dtype(raw_df[c])
            ]
        if not tag_cols:
            raise ValueError("SWaT CSV does not contain recognized sensor/actuator tag columns.")

        cleaned = _clean_numeric_frame(raw_df, tag_cols)
        out = pd.DataFrame({"timestamp": timestamps})
        for col in tag_cols:
            out[col] = cleaned[col].to_numpy(dtype=float)

        label_col = "Normal/Attack" if "Normal/Attack" in raw_df.columns else None
        if "Failure_Risk" in raw_df.columns:
            risk_series = pd.to_numeric(raw_df["Failure_Risk"], errors="coerce").ffill().bfill()
            out["Failure_Risk"] = np.clip(risk_series.fillna(0.1).to_numpy(dtype=float), 0.01, 0.99)
        elif label_col is not None:
            labels = raw_df[label_col].astype(str).str.replace(" ", "", regex=False).str.lower()
            is_attack = (labels != "normal").astype(float).to_numpy()
            smoothed = pd.Series(is_attack).ewm(span=5).mean().to_numpy(dtype=float)
            out["Failure_Risk"] = np.clip(0.05 + 0.85 * smoothed, 0.01, 0.99)
        else:
            ref = out[tag_cols[0]].to_numpy(dtype=float)
            z = (ref - np.median(ref)) / max(float(np.std(ref)), 1e-3)
            out["Failure_Risk"] = np.clip(1.0 / (1.0 + np.exp(-(z - 1.0))), 0.02, 0.98)

        events = _threshold_events(
            timestamps, out["Failure_Risk"].to_numpy(dtype=float), 0.60, "swat_attack_alert"
        )
    else:
        out, events = _generate_swat_fallback(n_steps=n_steps, seed=seed)

    node_metadata: dict[str, NodeMetadata] = {}
    for col in out.columns:
        if col == "timestamp":
            continue
        if col == "Failure_Risk":
            node_metadata[col] = NodeMetadata(
                name=col,
                role="failure",
                controllable=False,
                tier=3,
                unit="prob",
            )
            continue

        is_actuator = col.startswith(("MV", "P", "UV")) and not col.startswith("PIT")
        is_symptom = col.startswith("AIT")
        if is_actuator:
            is_ctrl = float(out[col].std()) > 1e-8
            node_metadata[col] = NodeMetadata(
                name=col,
                role="actuator",
                controllable=is_ctrl,
                tier=0,
                unit="state",
                bounds=_bounds_from_series(out[col]) if is_ctrl else None,
            )
        elif is_symptom:
            node_metadata[col] = NodeMetadata(
                name=col,
                role="symptom",
                controllable=False,
                tier=2,
                unit="ppm/pH",
            )
        else:
            node_metadata[col] = NodeMetadata(
                name=col,
                role="state",
                controllable=False,
                tier=1,
                unit="L/m or mm",
            )

    dag = nx.DiGraph(
        [
            ("MV101", "LIT101"),
            ("LIT101", "Failure_Risk"),
            ("LIT101", "AIT201"),
        ]
    )
    return LoadedDataset(
        dataset_source="swat",
        scenario_name=scenario_name,
        telemetry=out,
        events=events,
        node_metadata=node_metadata,
        target_var="Failure_Risk",
        ground_truth_dag=dag if all(n in out.columns for n in dag.nodes) else None,
        description="SWaT Secure Water Treatment (51 sensors & actuators across P1-P6 stages)",
    )


def _generate_swat_fallback(n_steps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic 51-tag SWaT P1 tank-overflow cyber-attack scenario."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps, dtype=float)
    ramp = np.clip((t - int(0.45 * n_steps)) / max(1.0, 0.55 * n_steps), 0.0, 1.0)

    data: dict[str, np.ndarray] = {"timestamp": t}
    for tag in SWAT_ALL_TAGS:
        if tag.startswith(("MV", "P", "UV")) and not tag.startswith("PIT"):
            data[tag] = np.full(n_steps, 2.0)  # stable closed/open state unless faulted
        else:
            data[tag] = 50.0 + rng.normal(0.0, 0.35, size=n_steps)

    # Spoofed/stuck motorized inlet valve MV101 drives tank level LIT101 overflow
    mv101 = np.clip(1.0 + 1.8 * ramp + rng.normal(0.0, 0.08, size=n_steps), 0.0, 3.0)
    data["MV101"] = mv101

    lit101 = np.zeros(n_steps, dtype=float)
    lit101[0] = 500.0
    for k in range(1, n_steps):
        target = 500.0 + 160.0 * (mv101[k - 1] - 1.0)
        lit101[k] = 0.65 * lit101[k - 1] + 0.35 * target + rng.normal(0.0, 2.0)
    data["LIT101"] = lit101
    data["FIT101"] = 2.5 + 0.008 * (lit101 - 500.0) + rng.normal(0.0, 0.05, size=n_steps)
    data["AIT201"] = 250.0 + 0.12 * (lit101 - 500.0) + rng.normal(0.0, 0.8, size=n_steps)

    logits = 0.03 * (lit101 - 690.0)
    risk = np.clip(1.0 / (1.0 + np.exp(-logits)), 0.01, 0.99)
    data["Failure_Risk"] = risk

    df = pd.DataFrame(data)
    events = _threshold_events(t, risk, threshold=0.65, event_type="swat_p1_overflow_alert")
    return df, events


def _infer_role(col_name: str) -> str:
    """Heuristically classify a custom CSV/JSON column into CausalTwin domain roles."""
    low = col_name.lower()
    if any(tok in low for tok in ("fail", "risk", "hazard", "rul")):
        return "failure"
    if any(tok in low for tok in ("actuator", "valve", "pump", "feed", "speed", "xmv", "op_")):
        return "actuator"
    if any(tok in low for tok in ("symptom", "alarm", "vibration", "exhaust", "ait", "spike")):
        return "symptom"
    return "state"


def load_custom_dataframe(
    df: pd.DataFrame,
    scenario_name: str = "custom_upload",
    target_var: str = "Failure_Risk",
    timestamp_col: str = "timestamp",
    column_roles: dict[str, str] | None = None,
) -> LoadedDataset:
    """Normalize an arbitrary user DataFrame into a CausalTwin ``LoadedDataset``."""
    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    timestamps = _extract_timestamps(df, timestamp_col=timestamp_col)
    excluded = {timestamp_col, "timestamp", "timestamp_s", "Timestamp"}
    candidate_cols = [c for c in df.columns if c not in excluded]
    numeric_cols: list[str] = []
    for col in candidate_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if not coerced.isna().all():
            numeric_cols.append(col)

    if not numeric_cols:
        raise ValueError("Uploaded dataset must include at least one numeric channel.")

    cleaned = _clean_numeric_frame(df, numeric_cols)
    out = pd.DataFrame({"timestamp": timestamps})
    for col in numeric_cols:
        out[col] = cleaned[col].to_numpy(dtype=float)

    effective_target = target_var if target_var in out.columns else "Failure_Risk"
    if effective_target not in out.columns:
        # Synthesize bounded anomaly hazard from the highest-variance non-actuator column
        ref_col = max(numeric_cols, key=lambda c: float(out[c].std()))
        ref = out[ref_col].to_numpy(dtype=float)
        std_val = max(float(np.std(ref)), 1e-6)
        z = (ref - float(np.median(ref))) / std_val
        out[effective_target] = np.clip(1.0 / (1.0 + np.exp(-z)), 0.01, 0.99)

    role_map = dict(column_roles or {})
    tier_for_role = {"actuator": 0, "state": 1, "symptom": 2, "failure": 3}

    node_metadata: dict[str, NodeMetadata] = {}
    for col in out.columns:
        if col == "timestamp":
            continue
        if col == effective_target:
            role = "failure"
        else:
            role = role_map.get(col) or _infer_role(col)
        if role not in tier_for_role:
            role = "state"
        is_ctrl = role == "actuator" and float(out[col].std()) > 1e-8
        node_metadata[col] = NodeMetadata(
            name=col,
            role=role,
            controllable=is_ctrl,
            tier=tier_for_role[role],
            unit="prob" if role == "failure" else "unit",
            bounds=_bounds_from_series(out[col]) if is_ctrl else None,
        )

    events = _threshold_events(
        timestamps,
        out[effective_target].to_numpy(dtype=float),
        threshold=0.70,
        event_type="custom_threshold_alert",
    )
    return LoadedDataset(
        dataset_source="upload",
        scenario_name=scenario_name,
        telemetry=out,
        events=events,
        node_metadata=node_metadata,
        target_var=effective_target,
        ground_truth_dag=None,
        description=f"Custom uploaded telemetry ({len(out.columns) - 1} channels)",
    )


def load_custom_csv(
    source: str | Path | bytes,
    scenario_name: str = "custom_csv",
    target_var: str = "Failure_Risk",
    timestamp_col: str = "timestamp",
    column_roles: dict[str, str] | None = None,
) -> LoadedDataset:
    """Load custom telemetry from a CSV file path or raw CSV bytes."""
    if isinstance(source, bytes):
        df = pd.read_csv(io.BytesIO(source))
    else:
        df = pd.read_csv(Path(source))
    return load_custom_dataframe(
        df=df,
        scenario_name=scenario_name,
        target_var=target_var,
        timestamp_col=timestamp_col,
        column_roles=column_roles,
    )


def load_custom_json(
    raw_bytes: bytes,
    scenario_name: str = "custom_json",
    target_var: str = "Failure_Risk",
    timestamp_col: str = "timestamp",
    column_roles: dict[str, str] | None = None,
) -> LoadedDataset:
    """Load custom telemetry from JSON bytes (records list or columnar mapping)."""
    payload = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(payload, dict) and "records" in payload:
        payload = payload["records"]
    df = pd.DataFrame(payload)
    return load_custom_dataframe(
        df=df,
        scenario_name=scenario_name,
        target_var=target_var,
        timestamp_col=timestamp_col,
        column_roles=column_roles,
    )


def load_dataset(
    dataset_source: str,
    scenario_name: str = "default",
    n_steps: int = 300,
    seed: int = 42,
    fixture_path: str | Path | None = None,
) -> LoadedDataset:
    """Dispatch dataset loading for ``synthetic``, ``tep``, ``cmapss``, or ``swat``."""
    src = dataset_source.lower().strip()
    if src == "synthetic":
        sc = "valve_stiction" if scenario_name == "default" else scenario_name
        bench: BenchmarkDataset = generate_benchmark_dataset(
            n_steps=n_steps, dt_seconds=1.0, seed=seed
        )
        return LoadedDataset(
            dataset_source="synthetic",
            scenario_name=sc,
            telemetry=bench.telemetry,
            events=bench.events,
            node_metadata=bench.node_metadata,
            target_var="Failure_Risk",
            ground_truth_dag=bench.ground_truth_dag,
            description="Synthetic Cyber-Physical Valve Stiction Benchmark",
        )
    if src == "tep":
        sc = "idv4_cooling_water" if scenario_name == "default" else scenario_name
        return load_tep_dataset(csv_path=fixture_path, scenario_name=sc, n_steps=n_steps, seed=seed)
    if src == "cmapss":
        sc = "FD001_turbofan" if scenario_name == "default" else scenario_name
        return load_cmapss_dataset(
            csv_path=fixture_path, scenario_name=sc, n_steps=n_steps, seed=seed
        )
    if src == "swat":
        sc = "p1_tank_overflow_attack" if scenario_name == "default" else scenario_name
        return load_swat_dataset(
            csv_path=fixture_path, scenario_name=sc, n_steps=n_steps, seed=seed
        )
    raise ValueError(f"Unsupported dataset_source '{dataset_source}'.")


def get_dataset_catalog() -> list[dict[str, Any]]:
    """Return catalog metadata for all built-in dataset connectors."""
    specs = [
        ("synthetic", "Synthetic SCM Sandbox", ["valve_stiction"]),
        ("tep", "Tennessee Eastman Process (53 ch)", ["idv4_cooling_water", "idv1_feed_ratio"]),
        ("cmapss", "NASA C-MAPSS Turbofan (21 sensors)", ["FD001_turbofan"]),
        ("swat", "SWaT Water Treatment (51 tags)", ["p1_tank_overflow_attack"]),
    ]
    catalog: list[dict[str, Any]] = []
    for ds_id, title, scenarios in specs:
        sample = load_dataset(ds_id, scenario_name=scenarios[0], n_steps=30, seed=42)
        catalog.append(
            {
                "dataset_id": ds_id,
                "name": title,
                "description": sample.description,
                "default_scenario": scenarios[0],
                "scenarios": scenarios,
                "target_var": sample.target_var,
                "channels": list(sample.node_metadata.values()),
                "available_locally": True,
            }
        )
    return catalog
