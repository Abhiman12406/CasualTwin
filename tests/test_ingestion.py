"""Unit tests for causaltwin.ingestion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causaltwin.benchmark_data import generate_benchmark_dataset
from causaltwin.ingestion import (
    IngestionConfig,
    compute_hawkes_decay_intensity,
    synchronize_dual_stream,
)


def test_hawkes_decay_intensity_is_causal_and_decays_at_half_life() -> None:
    grid = np.array([0.0, 5.0, 10.0, 15.0])
    events_t = np.array([5.0])
    events_s = np.array([2.0])

    intensity = compute_hawkes_decay_intensity(
        grid_timestamps=grid,
        event_timestamps=events_t,
        event_severities=events_s,
        half_life_seconds=5.0,
    )
    assert intensity[0] == pytest.approx(0.0)
    assert intensity[1] == pytest.approx(2.0)
    assert intensity[2] == pytest.approx(1.0)
    assert intensity[3] == pytest.approx(0.5)


def test_synchronize_dual_stream_handles_missing_values_and_events() -> None:
    ds = generate_benchmark_dataset(n_steps=80, seed=11)
    telemetry_with_nans = ds.telemetry.copy()
    telemetry_with_nans.loc[5, "Machine_Temp"] = np.nan
    telemetry_with_nans.loc[20, "Symptom_Z"] = np.nan

    stream = synchronize_dual_stream(
        telemetry=telemetry_with_nans,
        events=ds.events,
        config=IngestionConfig(dt_seconds=1.0, event_half_life_seconds=4.0),
    )

    assert not stream.data.isna().any().any()
    assert len(stream.data) == 80
    assert stream.total_events_ingested == len(ds.events)
    if not ds.events.empty:
        assert len(stream.event_channels) >= 1
        for col in stream.event_channels:
            assert (stream.data[col] >= 0.0).all()


def test_synchronize_dual_stream_without_events() -> None:
    df = pd.DataFrame({"timestamp": [0.0, 2.0, 4.0], "X": [1.0, 3.0, 5.0]})
    stream = synchronize_dual_stream(df, events=None, config=IngestionConfig(dt_seconds=1.0))
    assert len(stream.data) == 5
    assert stream.data["X"].tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stream.event_channels == []
