"""Unit tests for causaltwin.explanation."""

from __future__ import annotations

import math

import pytest

from causaltwin.benchmark_data import generate_benchmark_dataset
from causaltwin.discovery import discover_causal_dag
from causaltwin.explanation import (
    ExplanationConfig,
    compute_e_value,
    explain_and_refute,
)
from causaltwin.ingestion import synchronize_dual_stream
from causaltwin.recommender import RecourseConfig, recommend_minimal_recourse
from causaltwin.scm import StructuralCausalModel


def test_compute_e_value_protective_and_edge_cases() -> None:
    rr, e_val = compute_e_value(0.82, 0.18)
    assert rr == pytest.approx(0.18 / 0.82, rel=1e-5)
    assert e_val == pytest.approx(8.58, abs=0.02)
    assert isinstance(e_val, float) and math.isfinite(e_val)

    # Neutral risk ratio
    rr_eq, e_eq = compute_e_value(0.50, 0.50)
    assert rr_eq == pytest.approx(1.0)
    assert e_eq == pytest.approx(1.0)

    # Risk-increasing ratio (RR > 1)
    rr_inc, e_inc = compute_e_value(0.20, 0.60)
    assert rr_inc == pytest.approx(3.0)
    assert e_inc == pytest.approx(3.0 + math.sqrt(6.0))

    # Zero risk boundary never produces NaN, inf, or complex
    _, e_zero = compute_e_value(0.80, 0.0)
    assert math.isfinite(e_zero) and e_zero >= 1.0


def test_explain_and_refute_passes_all_checks_on_benchmark() -> None:
    ds = generate_benchmark_dataset(n_steps=300, seed=42)
    stream = synchronize_dual_stream(ds.telemetry, ds.events)
    disc = discover_causal_dag(stream.data, node_metadata=ds.node_metadata)
    scm = StructuralCausalModel.fit(stream.data, disc.dag, node_metadata=ds.node_metadata)
    rec = recommend_minimal_recourse(
        scm,
        stream.data.tail(10),
        ds.node_metadata,
        config=RecourseConfig(safety_threshold=0.20, seed=42),
    )

    report = explain_and_refute(
        data=stream.data,
        dag=disc.dag,
        scm=scm,
        recommendation=rec,
        node_metadata=ds.node_metadata,
        config=ExplanationConfig(n_placebo_trials=4, n_sensitivity_trials=15, seed=42),
    )

    assert report.root_cause_variable == "Actuator_X"
    assert ["Actuator_X", "Machine_Temp", "Failure_Risk"] in report.causal_paths
    assert report.placebo_passed is True
    assert report.placebo_effect < 0.05
    assert report.confounder_passed is True
    assert report.confounder_sensitivity_score >= 0.70
    assert math.isfinite(report.e_value) and report.e_value > 5.0
    assert report.all_checks_passed is True

    spurious_names = {s.variable for s in report.spurious_correlates}
    assert "Symptom_Z" in spurious_names
    assert "Actuator_X" in report.summary
    assert "Symptom_Z" in report.summary
    assert "E-value" in report.summary


def test_explain_and_refute_handles_noop_recommendation() -> None:
    ds = generate_benchmark_dataset(n_steps=120, seed=42)
    disc = discover_causal_dag(ds.telemetry, node_metadata=ds.node_metadata)
    scm = StructuralCausalModel.fit(ds.telemetry, disc.dag, node_metadata=ds.node_metadata)
    safe_rec = recommend_minimal_recourse(
        scm,
        ds.telemetry.head(10),
        ds.node_metadata,
        config=RecourseConfig(safety_threshold=0.20),
    )
    report = explain_and_refute(
        data=ds.telemetry,
        dag=disc.dag,
        scm=scm,
        recommendation=safe_rec,
        node_metadata=ds.node_metadata,
    )
    assert report.placebo_passed is True
    assert report.e_value == pytest.approx(1.0)
