"""Dual-stream temporal ingestion: continuous telemetry + asynchronous discrete events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IngestionConfig:
    """Configuration for synchronizing continuous telemetry and discrete events."""

    dt_seconds: float = 1.0
    event_half_life_seconds: float = 5.0
    timestamp_col: str = "timestamp"


@dataclass
class IngestedStream:
    """Synchronized multi-channel feature matrix and ingestion diagnostics."""

    data: pd.DataFrame
    continuous_channels: list[str]
    event_channels: list[str]
    total_events_ingested: int


def compute_hawkes_decay_intensity(
    grid_timestamps: np.ndarray,
    event_timestamps: np.ndarray,
    event_severities: np.ndarray,
    half_life_seconds: float,
) -> np.ndarray:
    """Compute causal exponential-decay intensity from asynchronous discrete events.

    For each grid timestamp ``t``, sums ``severity * exp(-(t - t_i) / tau)`` over all
    events with ``t_i <= t``, where ``tau = half_life_seconds / ln(2)``.
    """
    if half_life_seconds <= 0.0:
        raise ValueError("half_life_seconds must be positive.")

    intensity = np.zeros_like(grid_timestamps, dtype=float)
    if len(event_timestamps) == 0:
        return intensity

    tau = half_life_seconds / np.log(2.0)
    # Vectorized causal kernel: (n_grid, n_events) masked to t_grid >= t_event
    dt = grid_timestamps[:, None] - event_timestamps[None, :]
    valid = dt >= 0.0
    kernel = np.where(valid, np.exp(-np.maximum(dt, 0.0) / tau), 0.0)
    return kernel @ event_severities


def synchronize_dual_stream(
    telemetry: pd.DataFrame,
    events: pd.DataFrame | None = None,
    config: IngestionConfig | None = None,
) -> IngestedStream:
    """Synchronize irregular/multi-rate telemetry and discrete events onto a uniform grid."""
    cfg = config or IngestionConfig()
    if cfg.timestamp_col not in telemetry.columns:
        raise ValueError(f"Missing timestamp column '{cfg.timestamp_col}' in telemetry.")
    if telemetry.empty:
        raise ValueError("telemetry DataFrame cannot be empty.")

    df = telemetry.sort_values(cfg.timestamp_col).reset_index(drop=True)
    t_min = float(df[cfg.timestamp_col].iloc[0])
    t_max = float(df[cfg.timestamp_col].iloc[-1])

    grid_t = np.arange(t_min, t_max + 0.5 * cfg.dt_seconds, cfg.dt_seconds, dtype=float)
    if len(grid_t) == 0:
        grid_t = np.array([t_min], dtype=float)

    numeric_cols = [
        c for c in df.columns if c != cfg.timestamp_col and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not numeric_cols:
        raise ValueError("telemetry must contain at least one numeric channel.")

    synced = pd.DataFrame({cfg.timestamp_col: grid_t})
    raw_t = df[cfg.timestamp_col].to_numpy(dtype=float)

    for col in numeric_cols:
        series = df[col].interpolate(method="linear").ffill().bfill().to_numpy(dtype=float)
        synced[col] = np.interp(grid_t, raw_t, series)

    event_channels: list[str] = []
    total_events = 0

    if events is not None and not events.empty:
        if "timestamp" not in events.columns or "event_type" not in events.columns:
            raise ValueError("events DataFrame must contain 'timestamp' and 'event_type' columns.")
        ev = events.copy()
        if "severity" not in ev.columns:
            ev["severity"] = 1.0
        total_events = len(ev)

        for event_type, group in ev.groupby("event_type", sort=True):
            col_name = f"event_{event_type}_intensity"
            ev_t = group["timestamp"].to_numpy(dtype=float)
            ev_s = group["severity"].fillna(1.0).to_numpy(dtype=float)
            synced[col_name] = compute_hawkes_decay_intensity(
                grid_timestamps=grid_t,
                event_timestamps=ev_t,
                event_severities=ev_s,
                half_life_seconds=cfg.event_half_life_seconds,
            )
            event_channels.append(col_name)

    return IngestedStream(
        data=synced,
        continuous_channels=numeric_cols,
        event_channels=event_channels,
        total_events_ingested=total_events,
    )
