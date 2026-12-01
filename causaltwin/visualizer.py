"""Static PNG and standalone interactive HTML5 visualization exports."""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from causaltwin.benchmark_data import NodeMetadata
from causaltwin.discovery import DiscoveryResult
from causaltwin.explanation import ExplanationReport
from causaltwin.ingestion import IngestedStream
from causaltwin.recommender import RecourseRecommendation
from causaltwin.simulator import SimulationResult


@dataclass(frozen=True)
class CorrelationVsInterventionMetric:
    """Comparison of Level 1 observational correlation vs Level 2 interventional effect."""

    variable: str
    observational_correlation: float
    interventional_risk_reduction: float
    controllable: bool


@dataclass(frozen=True)
class VisualizationOutputs:
    """File paths of all exported visualization artifacts."""

    telemetry_png: Path
    correlation_vs_intervention_png: Path
    what_if_rollouts_png: Path
    dashboard_html: Path


def _save_figure(fig: Figure, path: Path) -> None:
    """Render a matplotlib Figure via Agg canvas without requiring a GUI display."""
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())


def plot_telemetry_timeseries(stream: IngestedStream, output_path: Path) -> Path:
    """Export multi-channel telemetry and Hawkes event intensity chart as PNG."""
    df = stream.data
    t = df["timestamp"].to_numpy(dtype=float)

    fig = Figure(figsize=(11, 7.5), facecolor="#0A0E17")
    axes = fig.subplots(3, 1, sharex=True)
    for ax in axes:
        ax.set_facecolor("#101622")
        ax.tick_params(colors="#94A3B8", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#1E293B")
        ax.grid(True, color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.7)

    # Panel 1: Controllable actuators
    if "Actuator_X" in df.columns:
        axes[0].plot(t, df["Actuator_X"], color="#38BDF8", linewidth=2.0, label="Actuator_X (%)")
    if "Feed_Rate" in df.columns:
        axes[0].plot(
            t,
            df["Feed_Rate"],
            color="#818CF8",
            linewidth=1.5,
            alpha=0.85,
            label="Feed_Rate (L/min)",
        )
    axes[0].set_title(
        "CausalTwin Telemetry Stream & Hawkes Event Intensities",
        color="#F1F5F9",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    axes[0].set_ylabel("Actuators", color="#CBD5E1", fontsize=9)
    axes[0].legend(loc="upper left", facecolor="#0D121C", edgecolor="#334155", labelcolor="#F1F5F9")

    # Panel 2: Machine Temp + Symptom Z
    if "Machine_Temp" in df.columns:
        axes[1].plot(
            t,
            df["Machine_Temp"],
            color="#10B981",
            linewidth=2.0,
            label="Machine_Temp (°C)",
        )
    axes[1].set_ylabel("Temp (°C)", color="#10B981", fontsize=9)
    if "Symptom_Z" in df.columns:
        ax_r = axes[1].twinx()
        ax_r.plot(
            t,
            df["Symptom_Z"],
            color="#F59E0B",
            linewidth=1.8,
            linestyle="--",
            label="Symptom_Z (bar)",
        )
        ax_r.set_ylabel("Symptom_Z (bar)", color="#F59E0B", fontsize=9)
        ax_r.tick_params(colors="#F59E0B", labelsize=9)
        for spine in ax_r.spines.values():
            spine.set_color("#1E293B")
        lines1, labels1 = axes[1].get_legend_handles_labels()
        lines2, labels2 = ax_r.get_legend_handles_labels()
        axes[1].legend(
            lines1 + lines2,
            labels1 + labels2,
            loc="upper left",
            facecolor="#0D121C",
            edgecolor="#334155",
            labelcolor="#F1F5F9",
        )

    # Panel 3: Failure risk & Hawkes event intensities
    if "Failure_Risk" in df.columns:
        axes[2].plot(t, df["Failure_Risk"], color="#F43F5E", linewidth=2.2, label="Failure_Risk")
        axes[2].axhline(
            0.20, color="#10B981", linestyle=":", linewidth=1.4, label="Safety Limit (20%)"
        )
    for idx, ev_col in enumerate(stream.event_channels):
        color = "#A78BFA" if idx % 2 == 0 else "#C084FC"
        scaled = np.clip(df[ev_col].to_numpy(dtype=float), 0.0, 3.0) / 3.0
        axes[2].fill_between(t, 0.0, scaled, color=color, alpha=0.22, label=f"{ev_col} (norm)")
    axes[2].set_ylim(-0.02, 1.05)
    axes[2].set_ylabel("Risk / Event", color="#CBD5E1", fontsize=9)
    axes[2].set_xlabel("Time (seconds)", color="#CBD5E1", fontsize=10)
    axes[2].legend(
        loc="upper left",
        fontsize=8,
        facecolor="#0D121C",
        edgecolor="#334155",
        labelcolor="#F1F5F9",
    )

    fig.tight_layout()
    _save_figure(fig, output_path)
    return output_path


def plot_correlation_vs_intervention(
    metrics: list[CorrelationVsInterventionMetric],
    output_path: Path,
) -> Path:
    """Export Level 1 Correlation vs Level 2 Interventional Risk Reduction bar chart."""
    labels = [m.variable for m in metrics]
    corr_vals = [abs(m.observational_correlation) * 100.0 for m in metrics]
    int_vals = [max(0.0, m.interventional_risk_reduction) * 100.0 for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig = Figure(figsize=(9.5, 5.2), facecolor="#0A0E17")
    ax = fig.subplots(1, 1)
    ax.set_facecolor("#101622")
    ax.tick_params(colors="#CBD5E1", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
    ax.grid(True, axis="y", color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.7)

    bars1 = ax.bar(
        x - width / 2,
        corr_vals,
        width,
        color="#F59E0B",
        alpha=0.9,
        label="Level 1: |Observational Correlation| (%)",
    )
    bars2 = ax.bar(
        x + width / 2,
        int_vals,
        width,
        color="#38BDF8",
        alpha=0.95,
        label="Level 2: Interventional Risk Reduction do(X) (%)",
    )

    for bar in bars1:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            color="#FCD34D",
            fontsize=9,
        )
    for bar in bars2:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            color="#7DD3FC",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="#F1F5F9", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(corr_vals + int_vals + [20.0]) * 1.18)
    ax.set_ylabel("Magnitude (%)", color="#CBD5E1", fontsize=10)
    ax.set_title(
        "Pearl Level 1 (Correlation) vs. Level 2 (do-Calculus Intervention)",
        color="#F1F5F9",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper right", facecolor="#0D121C", edgecolor="#334155", labelcolor="#F1F5F9")

    fig.tight_layout()
    _save_figure(fig, output_path)
    return output_path


def plot_what_if_rollouts(
    actuator_sim: SimulationResult,
    symptom_sim: SimulationResult,
    safety_threshold: float,
    output_path: Path,
) -> Path:
    """Export Monte Carlo what-if rollout curves comparing baseline, do(Actuator), do(Symptom)."""
    target = actuator_sim.target_var
    steps = np.arange(1, actuator_sim.horizon_steps + 1)

    base = actuator_sim.baseline[target]
    act = actuator_sim.intervened[target]
    sym = symptom_sim.intervened[target]

    fig = Figure(figsize=(10, 5.4), facecolor="#0A0E17")
    ax = fig.subplots(1, 1)
    ax.set_facecolor("#101622")
    ax.tick_params(colors="#CBD5E1", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
    ax.grid(True, color="#1E293B", linestyle="--", linewidth=0.6, alpha=0.7)

    # Baseline band & mean
    ax.fill_between(steps, base.p05 * 100, base.p95 * 100, color="#F43F5E", alpha=0.14)
    ax.plot(
        steps, base.mean * 100, color="#F43F5E", linewidth=2.3, label="Baseline (No Intervention)"
    )

    # Symptom Z intervention (overlaps baseline)
    ax.plot(
        steps,
        sym.mean * 100,
        color="#F59E0B",
        linewidth=2.0,
        linestyle="--",
        label="do(Symptom_Z) — Spurious Correlate (~0% Change)",
    )

    # Actuator X intervention with MC envelope
    ax.fill_between(steps, act.p05 * 100, act.p95 * 100, color="#38BDF8", alpha=0.22)
    ax.plot(
        steps,
        act.mean * 100,
        color="#38BDF8",
        linewidth=2.5,
        label="do(Actuator_X) — Minimal Causal Recourse (p05–p95)",
    )

    ax.axhline(
        safety_threshold * 100,
        color="#10B981",
        linestyle=":",
        linewidth=1.8,
        label=f"Safety Threshold ({safety_threshold:.0%})",
    )

    ax.set_ylim(-2, 102)
    ax.set_xlabel("Forecast Horizon (steps)", color="#CBD5E1", fontsize=10)
    ax.set_ylabel("Failure Risk (%)", color="#CBD5E1", fontsize=10)
    ax.set_title(
        "Counterfactual Monte Carlo Rollouts: Root Cause vs. Symptom Intervention",
        color="#F1F5F9",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="center right", facecolor="#0D121C", edgecolor="#334155", labelcolor="#F1F5F9")

    fig.tight_layout()
    _save_figure(fig, output_path)
    return output_path


def _build_dag_svg(
    dag: nx.DiGraph,
    node_metadata: dict[str, NodeMetadata] | None,
) -> str:
    """Render a clean inline SVG of the discovered causal DAG."""
    role_colors = {
        "actuator": "#38BDF8",
        "state": "#10B981",
        "symptom": "#F59E0B",
        "failure": "#F43F5E",
        "event": "#8B5CF6",
    }
    tiers: dict[int, list[str]] = {}
    for node in dag.nodes:
        meta = node_metadata.get(node) if node_metadata else None
        tier = meta.tier if meta else int(dag.nodes[node].get("tier", 1))
        tiers.setdefault(tier, []).append(node)

    sorted_tiers = sorted(tiers.keys())
    width, height = 760, 270
    positions: dict[str, tuple[float, float]] = {}
    n_tiers = max(len(sorted_tiers), 1)
    for idx_t, tier in enumerate(sorted_tiers):
        nodes_in_tier = sorted(tiers[tier])
        x = 95.0 + (width - 190.0) * (idx_t / max(n_tiers - 1, 1))
        n_nodes = len(nodes_in_tier)
        for idx_n, node in enumerate(nodes_in_tier):
            y = height / 2.0 if n_nodes == 1 else 65.0 + (height - 130.0) * (idx_n / (n_nodes - 1))
            positions[node] = (x, y)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="dag-svg" xmlns="http://www.w3.org/2000/svg">',
        "<defs>",
        '<marker id="arrow" viewBox="0 0 10 10" refX="26" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />',
        "</marker>",
        "</defs>",
    ]

    for u, v, attrs in dag.edges(data=True):
        x1, y1 = positions[u]
        x2, y2 = positions[v]
        lag = attrs.get("lag", 0)
        weight = attrs.get("weight", 0.0)
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0 - 8.0
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            'stroke="#475569" stroke-width="2" marker-end="url(#arrow)" />'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="{my:.1f}" fill="#94A3B8" font-size="11" '
            f'text-anchor="middle">lag={lag}, w={weight:.2f}</text>'
        )

    for node, (x, y) in positions.items():
        meta = node_metadata.get(node) if node_metadata else None
        role = meta.role if meta else str(dag.nodes[node].get("role", "state"))
        color = role_colors.get(role, "#38BDF8")
        safe_label = html.escape(node)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="26" fill="{color}" fill-opacity="0.14" />'
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="#0B101B" '
            f'stroke="{color}" stroke-width="2.5" />'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 38:.1f}" fill="#F1F5F9" font-size="12" '
            f'font-weight="600" text-anchor="middle">{safe_label}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{y + 52:.1f}" fill="#64748B" font-size="10" '
            f'text-anchor="middle">{html.escape(role.upper())}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_rollout_svg(
    actuator_sim: SimulationResult,
    symptom_sim: SimulationResult,
    safety_threshold: float,
) -> str:
    """Render an inline SVG trajectory comparison chart for offline HTML viewing."""
    width, height = 640, 260
    pad_l, pad_r, pad_t, pad_b = 48, 20, 20, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    target = actuator_sim.target_var
    n = actuator_sim.horizon_steps

    def to_xy(step_idx: int, prob: float) -> tuple[float, float]:
        x = pad_l + (step_idx / max(n - 1, 1)) * plot_w
        y = pad_t + (1.0 - float(np.clip(prob, 0.0, 1.0))) * plot_h
        return x, y

    def poly_points(arr: np.ndarray) -> str:
        return " ".join(f"{to_xy(i, v)[0]:.1f},{to_xy(i, v)[1]:.1f}" for i, v in enumerate(arr))

    base = actuator_sim.baseline[target]
    act = actuator_sim.intervened[target]
    sym = symptom_sim.intervened[target]

    upper = [to_xy(i, v) for i, v in enumerate(act.p95)]
    lower = [to_xy(i, v) for i, v in reversed(list(enumerate(act.p05)))]
    band_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in (upper + lower))
    _, thresh_y = to_xy(0, safety_threshold)

    return "\n".join(
        [
            f'<svg viewBox="0 0 {width} {height}" class="rollout-svg" '
            'xmlns="http://www.w3.org/2000/svg">',
            f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
            'fill="#0B101B" stroke="#1E293B" />',
            f'<line x1="{pad_l}" y1="{thresh_y:.1f}" x2="{width - pad_r}" y2="{thresh_y:.1f}" '
            'stroke="#10B981" stroke-dasharray="5,4" stroke-width="1.5" />',
            f'<text x="{width - pad_r - 4}" y="{thresh_y - 5:.1f}" fill="#10B981" '
            'font-size="10" text-anchor="end">Safety 20%</text>',
            f'<polygon points="{band_pts}" fill="#38BDF8" fill-opacity="0.18" />',
            f'<polyline fill="none" stroke="#F43F5E" stroke-width="2.2" '
            f'points="{poly_points(base.mean)}" />',
            f'<polyline fill="none" stroke="#F59E0B" stroke-width="2" stroke-dasharray="6,4" '
            f'points="{poly_points(sym.mean)}" />',
            f'<polyline fill="none" stroke="#38BDF8" stroke-width="2.5" '
            f'points="{poly_points(act.mean)}" />',
            f'<text x="{pad_l - 8}" y="{pad_t + 10}" fill="#94A3B8" font-size="10" '
            'text-anchor="end">100%</text>',
            f'<text x="{pad_l - 8}" y="{pad_t + plot_h}" fill="#94A3B8" font-size="10" '
            'text-anchor="end">0%</text>',
            f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" fill="#94A3B8" '
            f'font-size="11" text-anchor="middle">Horizon Steps (1..{n})</text>',
            "</svg>",
        ]
    )


def export_html_dashboard(
    discovery: DiscoveryResult,
    metrics: list[CorrelationVsInterventionMetric],
    actuator_sim: SimulationResult,
    symptom_sim: SimulationResult,
    recommendation: RecourseRecommendation,
    explanation: ExplanationReport,
    node_metadata: dict[str, NodeMetadata] | None,
    output_path: Path,
) -> Path:
    """Export a standalone dark-theme HTML5 dashboard with SVG DAG & rollout curves."""
    dag_svg = _build_dag_svg(discovery.dag, node_metadata)
    rollout_svg = _build_rollout_svg(actuator_sim, symptom_sim, recommendation.safety_threshold)

    metric_rows = "\n".join(
        f"""
        <tr>
          <td><strong>{html.escape(m.variable)}</strong></td>
          <td>{"Controllable Actuator" if m.controllable else "Read-Only Symptom"}</td>
          <td>{m.observational_correlation:+.3f}</td>
          <td class="{"pos" if m.interventional_risk_reduction > 0.1 else "muted"}">
            {m.interventional_risk_reduction:+.1%}
          </td>
        </tr>"""
        for m in metrics
    )

    sym_effect = next(
        (m.interventional_risk_reduction for m in metrics if m.variable == "Symptom_Z"),
        0.0,
    )
    act_effect = recommendation.risk_reduction

    status_label = (
        "ALL REFUTATION CHECKS PASSED" if explanation.all_checks_passed else "REVIEW REQUIRED"
    )
    method_label = html.escape(discovery.method_used)
    rec_var = html.escape(recommendation.variable)
    rec_delta = f"{recommendation.delta_pct:+.1f}%"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CausalTwin™ — Causal Digital Twin Dashboard</title>
  <style>
    body {{
      margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0A0E17; color: #F1F5F9; padding: 24px;
    }}
    .container {{ max-width: 1180px; margin: 0 auto; display: grid; gap: 20px; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; }}
    .eyebrow {{
      font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: #64748B;
    }}
    h1 {{ margin: 4px 0 0; font-size: 24px; }}
    .badge {{
      padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
      background: rgba(16, 185, 129, 0.12); color: #10B981;
      border: 1px solid rgba(16, 185, 129, 0.3);
    }}
    .card {{
      background: #101622; border: 1px solid rgba(255,255,255,0.08);
      border-radius: 16px; padding: 20px;
    }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
    .kpi-val {{ font-size: 28px; font-weight: 700; margin: 8px 0 4px; }}
    .split {{ display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 20px; }}
    .dag-svg, .rollout-svg {{ width: 100%; height: auto; display: block; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
    th, td {{
      text-align: left; padding: 10px 8px; border-bottom: 1px solid rgba(255,255,255,0.07);
    }}
    th {{ color: #94A3B8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }}
    .pos {{ color: #38BDF8; font-weight: 700; }}
    .muted {{ color: #94A3B8; }}
    .rose {{ color: #F43F5E; }}
    .emerald {{ color: #10B981; }}
    .cyan {{ color: #38BDF8; }}
    .amber {{ color: #F59E0B; }}
    .summary-box {{
      background: #0B101B; border-left: 3px solid #38BDF8; padding: 14px;
      border-radius: 8px; line-height: 1.55; color: #CBD5E1; font-size: 14px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <div class="eyebrow">CausalTwin™ Executive Report</div>
        <h1>Continuous Causal Digital Twin Command Center</h1>
      </div>
      <div class="badge">● {status_label}</div>
    </div>

    <div class="kpi-grid">
      <div class="card">
        <div class="eyebrow">Baseline Failure Hazard</div>
        <div class="kpi-val rose">{recommendation.baseline_risk:.1%}</div>
        <div class="muted">End-of-window unmitigated risk</div>
      </div>
      <div class="card">
        <div class="eyebrow">Root Cause Effect (do({rec_var}))</div>
        <div class="kpi-val cyan">-{act_effect:.1%}</div>
        <div class="muted">Drops risk to {recommendation.predicted_risk:.1%}</div>
      </div>
      <div class="card">
        <div class="eyebrow">Symptom Effect (do(Symptom_Z))</div>
        <div class="kpi-val amber">{sym_effect:.1%}</div>
        <div class="muted">Spurious downstream correlate</div>
      </div>
      <div class="card">
        <div class="eyebrow">Protective E-Value</div>
        <div class="kpi-val emerald">{explanation.e_value:.2f}</div>
        <div class="muted">
          Placebo={explanation.placebo_effect:.4f} |
          Stability={explanation.confounder_sensitivity_score:.3f}
        </div>
      </div>
    </div>

    <div class="card">
      <div class="eyebrow">Live Causal Topology (Discovered DAG — {method_label})</div>
      {dag_svg}
    </div>

    <div class="split">
      <div class="card">
        <div class="eyebrow">Counterfactual Simulation Rollouts (p05–p95)</div>
        <p class="muted" style="font-size:13px; margin:6px 0 12px;">
          Red: Baseline | Amber Dashed: do(Symptom_Z) | Cyan: do({rec_var} {rec_delta})
        </p>
        {rollout_svg}
      </div>
      <div class="card">
        <div class="eyebrow">Level 1 Correlation vs. Level 2 Intervention</div>
        <table>
          <thead>
            <tr>
              <th>Variable</th>
              <th>Role</th>
              <th>Obs. Corr</th>
              <th>do() Risk Drop</th>
            </tr>
          </thead>
          <tbody>
            {metric_rows}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="eyebrow" style="margin-bottom:10px;">
        Prescriptive Recourse &amp; Refutation Diagnostics
      </div>
      <div class="summary-box">{html.escape(explanation.summary)}</div>
    </div>
  </div>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def export_all_visualizations(
    stream: IngestedStream,
    discovery: DiscoveryResult,
    metrics: list[CorrelationVsInterventionMetric],
    actuator_sim: SimulationResult,
    symptom_sim: SimulationResult,
    recommendation: RecourseRecommendation,
    explanation: ExplanationReport,
    node_metadata: dict[str, NodeMetadata] | None = None,
    output_dir: str | Path = "visualizations",
) -> VisualizationOutputs:
    """Generate all 3 PNG charts and the standalone HTML5 dashboard."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    telemetry_png = plot_telemetry_timeseries(stream, out_dir / "telemetry_timeseries.png")
    corr_png = plot_correlation_vs_intervention(
        metrics, out_dir / "correlation_vs_intervention.png"
    )
    rollout_png = plot_what_if_rollouts(
        actuator_sim,
        symptom_sim,
        recommendation.safety_threshold,
        out_dir / "what_if_simulation_rollouts.png",
    )
    dashboard_html = export_html_dashboard(
        discovery=discovery,
        metrics=metrics,
        actuator_sim=actuator_sim,
        symptom_sim=symptom_sim,
        recommendation=recommendation,
        explanation=explanation,
        node_metadata=node_metadata,
        output_path=out_dir / "causaltwin_dashboard.html",
    )
    return VisualizationOutputs(
        telemetry_png=telemetry_png,
        correlation_vs_intervention_png=corr_png,
        what_if_rollouts_png=rollout_png,
        dashboard_html=dashboard_html,
    )
