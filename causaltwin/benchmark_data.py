"""Synthetic cyber-physical failure benchmark generator with ground-truth DAG."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class NodeMetadata:
    """Domain metadata and controllability constraints for a causal variable."""

    name: str
    role: str  # "actuator" | "state" | "symptom" | "failure" | "event"
    controllable: bool
    tier: int
    unit: str
    bounds: tuple[float, float] | None = None


@dataclass
class BenchmarkDataset:
    """Container for synthetic telemetry, discrete events, and ground-truth DAG."""

    telemetry: pd.DataFrame
    events: pd.DataFrame
    ground_truth_dag: nx.DiGraph
    node_metadata: dict[str, NodeMetadata]


def build_ground_truth_dag() -> nx.DiGraph:
    """Return the canonical ground-truth causal DAG for the valve-stiction scenario."""
    dag = nx.DiGraph()
    dag.add_edges_from(
        [
            ("Actuator_X", "Machine_Temp"),
            ("Feed_Rate", "Machine_Temp"),
            ("Machine_Temp", "Symptom_Z"),
            ("Machine_Temp", "Failure_Risk"),
        ]
    )
    return dag


def get_default_node_metadata() -> dict[str, NodeMetadata]:
    """Return domain tier and controllability metadata for benchmark variables."""
    return {
        "Actuator_X": NodeMetadata(
            name="Actuator_X",
            role="actuator",
            controllable=True,
            tier=0,
            unit="%",
            bounds=(10.0, 100.0),
        ),
        "Feed_Rate": NodeMetadata(
            name="Feed_Rate",
            role="actuator",
            controllable=True,
            tier=0,
            unit="L/min",
            bounds=(50.0, 150.0),
        ),
        "Machine_Temp": NodeMetadata(
            name="Machine_Temp",
            role="state",
            controllable=False,
            tier=1,
            unit="°C",
        ),
        "Symptom_Z": NodeMetadata(
            name="Symptom_Z",
            role="symptom",
            controllable=False,
            tier=2,
            unit="bar",
        ),
        "Failure_Risk": NodeMetadata(
            name="Failure_Risk",
            role="failure",
            controllable=False,
            tier=3,
            unit="prob",
        ),
    }


def generate_benchmark_dataset(
    n_steps: int = 300,
    dt_seconds: float = 1.0,
    seed: int | None = 42,
) -> BenchmarkDataset:
    """Generate deterministic multivariate telemetry and asynchronous discrete events.

    In this scenario, progressive valve stiction drift raises ``Actuator_X`` load,
    driving ``Machine_Temp`` upward and pushing ``Failure_Risk`` above 80% near the
    end of the window. ``Symptom_Z`` (exhaust pressure / vibration) is a downstream
    child of ``Machine_Temp``: strongly correlated with failure, yet intervening on it
    has zero causal effect on ``Failure_Risk``.
    """
    if n_steps < 20:
        raise ValueError("n_steps must be at least 20.")

    rng = np.random.default_rng(seed)
    timestamps = np.arange(n_steps, dtype=float) * dt_seconds

    # Progressive valve stiction drift in the final third of the window
    drift_ramp = np.clip((np.arange(n_steps) - int(0.45 * n_steps)) / (0.55 * n_steps), 0.0, 1.0)
    actuator_x = 45.0 + 38.0 * drift_ramp + rng.normal(0.0, 2.0, size=n_steps)
    actuator_x = np.clip(actuator_x, 10.0, 100.0)

    feed_rate = 100.0 + 4.0 * np.sin(timestamps / 15.0) + rng.normal(0.0, 2.5, size=n_steps)
    feed_rate = np.clip(feed_rate, 50.0, 150.0)

    # First-order lagged thermal dynamics: Machine_Temp_t depends on lagged & current drivers
    machine_temp = np.zeros(n_steps, dtype=float)
    machine_temp[0] = 62.0 + 0.25 * (actuator_x[0] - 45.0) + rng.normal(0.0, 0.8)
    for t in range(1, n_steps):
        target_temp = 62.0 + 0.78 * (actuator_x[t - 1] - 45.0) + 0.18 * (feed_rate[t - 1] - 100.0)
        machine_temp[t] = 0.65 * machine_temp[t - 1] + 0.35 * target_temp + rng.normal(0.0, 0.9)

    # Downstream symptom: strongly correlated with Machine_Temp & Failure_Risk
    symptom_z = np.zeros(n_steps, dtype=float)
    symptom_z[0] = 2.0 + 0.055 * (machine_temp[0] - 62.0) + rng.normal(0.0, 0.08)
    for t in range(1, n_steps):
        symptom_z[t] = (
            2.0
            + 0.058 * (machine_temp[t - 1] - 62.0)
            + 0.015 * (machine_temp[t] - 62.0)
            + rng.normal(0.0, 0.09)
        )

    # Logistic failure hazard driven by Machine_Temp (calibrated so end-of-window ~ 0.82-0.86)
    logits = 0.16 * (machine_temp - 80.5)
    failure_risk = 1.0 / (1.0 + np.exp(-logits))
    failure_event = (rng.random(n_steps) < failure_risk).astype(int)

    telemetry = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Actuator_X": actuator_x,
            "Feed_Rate": feed_rate,
            "Machine_Temp": machine_temp,
            "Symptom_Z": symptom_z,
            "Failure_Risk": failure_risk,
            "Failure_Event": failure_event,
        }
    )

    # Asynchronous discrete point-process events triggered when temperature / risk spikes
    event_rows: list[dict[str, float | str]] = []
    for t in range(n_steps):
        if machine_temp[t] > 76.0 and rng.random() < 0.25:
            event_rows.append(
                {
                    "timestamp": float(timestamps[t] + rng.uniform(0.05, 0.85) * dt_seconds),
                    "event_type": "valve_stiction_alert",
                    "severity": float(np.clip((machine_temp[t] - 74.0) / 20.0, 0.2, 1.0)),
                }
            )
        if symptom_z[t] > 3.1 and rng.random() < 0.20:
            event_rows.append(
                {
                    "timestamp": float(timestamps[t] + rng.uniform(0.05, 0.85) * dt_seconds),
                    "event_type": "pressure_spike",
                    "severity": float(np.clip((symptom_z[t] - 2.8) / 1.5, 0.2, 1.0)),
                }
            )

    events = pd.DataFrame(event_rows, columns=["timestamp", "event_type", "severity"])
    if not events.empty:
        events = events.sort_values("timestamp").reset_index(drop=True)

    return BenchmarkDataset(
        telemetry=telemetry,
        events=events,
        ground_truth_dag=build_ground_truth_dag(),
        node_metadata=get_default_node_metadata(),
    )
