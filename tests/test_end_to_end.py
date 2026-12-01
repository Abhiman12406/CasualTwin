"""End-to-end tests for CausalTwin pipeline, visualizer, and main_demo."""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import pytest

from main_demo import run_demo


def test_end_to_end_pipeline_and_visualizations(tmp_path: Path) -> None:
    res = run_demo(output_dir=tmp_path, n_steps=300, seed=42)

    assert res.elapsed_seconds < 30.0
    assert nx.is_directed_acyclic_graph(res.discovery.dag)

    by_var = {m.variable: m for m in res.metrics}
    assert by_var["Actuator_X"].interventional_risk_reduction > 0.35
    assert abs(by_var["Symptom_Z"].observational_correlation) > 0.50
    assert by_var["Symptom_Z"].interventional_risk_reduction == pytest.approx(0.0, abs=0.02)

    assert res.recommendation.feasible is True
    assert res.recommendation.variable == "Actuator_X"
    assert res.recommendation.predicted_risk < 0.20

    assert res.explanation.placebo_passed is True
    assert res.explanation.placebo_effect < 0.05
    assert res.explanation.confounder_passed is True
    assert math.isfinite(res.explanation.e_value) and res.explanation.e_value >= 1.0
    assert res.explanation.all_checks_passed is True

    outputs = [
        res.visualizations.telemetry_png,
        res.visualizations.correlation_vs_intervention_png,
        res.visualizations.what_if_rollouts_png,
        res.visualizations.dashboard_html,
    ]
    for path in outputs:
        assert path.exists()
        assert path.stat().st_size > 1000

    html_text = res.visualizations.dashboard_html.read_text(encoding="utf-8")
    assert "CausalTwin" in html_text
    assert "<svg" in html_text
    assert "Actuator_X" in html_text
    assert "Symptom_Z" in html_text
