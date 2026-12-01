"""Natural-language causal diagnostics, refutation suite, and protective E-value."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from causaltwin.benchmark_data import NodeMetadata
from causaltwin.discovery import DiscoveryConfig, discover_causal_dag, partial_correlation
from causaltwin.recommender import RecourseRecommendation
from causaltwin.scm import DoEngine, SCMConfig, StructuralCausalModel


@dataclass(frozen=True)
class ExplanationConfig:
    """Configuration for falsification tests and diagnostic explanation."""

    target_var: str = "Failure_Risk"
    horizon_steps: int = 30
    placebo_threshold: float = 0.05
    n_placebo_trials: int = 5
    n_sensitivity_trials: int = 25
    confounder_noise_frac: float = 0.03
    sensitivity_pass_threshold: float = 0.70
    seed: int = 42


@dataclass(frozen=True)
class SpuriousCorrelateInfo:
    """Summary of an observational correlate that has negligible interventional effect."""

    variable: str
    observational_correlation: float
    interventional_risk_reduction: float


@dataclass
class ExplanationReport:
    """Diagnostic narrative and automated causal refutation / sensitivity metrics."""

    summary: str
    root_cause_variable: str
    target_var: str
    causal_paths: list[list[str]]
    spurious_correlates: list[SpuriousCorrelateInfo] = field(default_factory=list)
    baseline_risk: float = 0.0
    intervened_risk: float = 0.0
    risk_reduction: float = 0.0
    placebo_effect: float = 0.0
    placebo_passed: bool = False
    confounder_sensitivity_score: float = 0.0
    confounder_mean_effect: float = 0.0
    confounder_std_effect: float = 0.0
    confounder_passed: bool = False
    risk_ratio: float = 1.0
    e_value: float = 1.0
    all_checks_passed: bool = False


def compute_e_value(baseline_risk: float, intervened_risk: float) -> tuple[float, float]:
    """Compute Risk Ratio and VanderWeele–Ding E-value with protective inversion.

    When an intervention lowers failure risk (``RR = R1 / R0 < 1``), the inverse
    ratio ``RR* = 1 / RR`` is evaluated so the E-value remains a finite real
    number ``>= 1.0``.
    """
    r0 = float(np.clip(baseline_risk, 1e-6, 1.0))
    r1 = float(np.clip(intervened_risk, 1e-6, 1.0))
    rr = r1 / r0

    if not math.isfinite(rr) or rr <= 0.0:
        return 1.0, 1.0

    rr_star = (1.0 / rr) if rr < 1.0 else rr
    radicand = max(0.0, rr_star * (rr_star - 1.0))
    e_val = rr_star + math.sqrt(radicand)
    return float(rr), float(max(1.0, e_val))


def run_placebo_refutation(
    data: pd.DataFrame,
    dag: nx.DiGraph,
    target_value: float,
    node_metadata: dict[str, NodeMetadata] | None = None,
    config: ExplanationConfig | None = None,
) -> tuple[float, bool]:
    """Inject a synthetic noise placebo actuator, re-run discovery + SCM, and verify ~0 effect."""
    cfg = config or ExplanationConfig()
    # Derive an independent RNG stream so placebo draws never collide with data-generator seeds.
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 99173]))
    placebo_col = "Dummy_Placebo_Var"

    effects: list[float] = []
    aug_meta = dict(node_metadata) if node_metadata else {}
    aug_meta[placebo_col] = NodeMetadata(
        name=placebo_col,
        role="actuator",
        controllable=True,
        tier=0,
        unit="unit",
    )
    vars_list = [n for n in dag.nodes if n in data.columns] + [placebo_col]

    for _ in range(max(1, cfg.n_placebo_trials)):
        aug_df = data.copy()
        aug_df[placebo_col] = rng.normal(50.0, 10.0, size=len(aug_df))
        disc = discover_causal_dag(
            data=aug_df,
            node_metadata=aug_meta,
            variables=vars_list,
            target_var=cfg.target_var,
            config=DiscoveryConfig(method="native"),
        )
        placebo_scm = StructuralCausalModel.fit(
            aug_df,
            disc.dag,
            node_metadata=aug_meta,
            config=SCMConfig(seed=cfg.seed),
        )
        engine = DoEngine(placebo_scm)
        res = engine.do(
            aug_df.tail(10),
            interventions={placebo_col: target_value},
            horizon_steps=cfg.horizon_steps,
        )
        effects.append(abs(res.delta[cfg.target_var]))

    mean_placebo_effect = float(np.mean(effects))
    return mean_placebo_effect, bool(mean_placebo_effect < cfg.placebo_threshold)


def run_confounder_sensitivity(
    data: pd.DataFrame,
    dag: nx.DiGraph,
    variable: str,
    target_value: float,
    node_metadata: dict[str, NodeMetadata] | None = None,
    config: ExplanationConfig | None = None,
) -> tuple[float, float, float, bool]:
    """Stress-test causal effect stability under simulated unobserved confounding noise."""
    cfg = config or ExplanationConfig()
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, 77419]))
    history = data.tail(10)

    model_cols = [n for n in dag.nodes if n in data.columns and n != cfg.target_var]
    col_stds = {
        col: max(float(np.std(data[col].to_numpy(dtype=float))), 1e-4) for col in model_cols
    }

    effects: list[float] = []
    for _ in range(max(1, cfg.n_sensitivity_trials)):
        perturbed = data.copy()
        # Shared latent confounder shock affecting both treatment and intermediates
        latent_u = rng.normal(0.0, 1.0, size=len(data))
        for col in model_cols:
            noise = rng.normal(0.0, cfg.confounder_noise_frac * col_stds[col], size=len(data))
            conf_shock = 0.5 * cfg.confounder_noise_frac * col_stds[col] * latent_u
            perturbed[col] = perturbed[col].to_numpy(dtype=float) + noise + conf_shock

        pert_scm = StructuralCausalModel.fit(
            perturbed,
            dag,
            node_metadata=node_metadata,
            config=SCMConfig(seed=cfg.seed),
        )
        engine = DoEngine(pert_scm)
        res = engine.do(
            history,
            interventions={variable: target_value},
            horizon_steps=cfg.horizon_steps,
        )
        effects.append(float(-res.delta[cfg.target_var]))

    mean_eff = float(np.mean(effects))
    std_eff = float(np.std(effects))
    score = float(np.clip(1.0 - std_eff / max(abs(mean_eff), 1e-6), 0.0, 1.0))
    passed = bool(score >= cfg.sensitivity_pass_threshold and mean_eff > 0.0)
    return score, mean_eff, std_eff, passed


def explain_and_refute(
    data: pd.DataFrame,
    dag: nx.DiGraph,
    scm: StructuralCausalModel,
    recommendation: RecourseRecommendation,
    node_metadata: dict[str, NodeMetadata] | None = None,
    config: ExplanationConfig | None = None,
) -> ExplanationReport:
    """Generate natural-language diagnostics and run placebo, sensitivity, and E-value checks."""
    cfg = config or ExplanationConfig()
    root_var = recommendation.variable
    target_var = cfg.target_var
    history = data.tail(10)
    engine = DoEngine(scm)

    causal_paths = (
        list(nx.all_simple_paths(dag, source=root_var, target=target_var))
        if root_var in dag and target_var in dag
        else []
    )

    # Identify spurious correlates (e.g. Symptom_Z) with high observational correlation
    # but negligible interventional effect.
    spurious: list[SpuriousCorrelateInfo] = []
    if target_var in data.columns:
        y_target = data[target_var].to_numpy(dtype=float)
        for col in scm.variables:
            if col in {root_var, target_var}:
                continue
            meta = node_metadata.get(col) if node_metadata else None
            if meta is not None and meta.controllable:
                continue
            obs_r, _ = partial_correlation(data[col].to_numpy(dtype=float), y_target, None)
            if abs(obs_r) >= 0.4:
                cur_val = float(data[col].iloc[-1])
                sym_res = engine.do(
                    history,
                    interventions={col: cur_val * 0.70},
                    horizon_steps=cfg.horizon_steps,
                )
                int_red = float(-sym_res.delta[target_var])
                if abs(int_red) < 0.05:
                    spurious.append(
                        SpuriousCorrelateInfo(
                            variable=col,
                            observational_correlation=obs_r,
                            interventional_risk_reduction=int_red,
                        )
                    )

    target_val = recommendation.target_value
    if recommendation.interventions:
        placebo_eff, placebo_ok = run_placebo_refutation(
            data=data,
            dag=dag,
            target_value=target_val,
            node_metadata=node_metadata,
            config=cfg,
        )
        sens_score, sens_mean, sens_std, sens_ok = run_confounder_sensitivity(
            data=data,
            dag=dag,
            variable=root_var,
            target_value=target_val,
            node_metadata=node_metadata,
            config=cfg,
        )
    else:
        placebo_eff, placebo_ok = 0.0, True
        sens_score, sens_mean, sens_std, sens_ok = 1.0, 0.0, 0.0, True

    rr, e_val = compute_e_value(recommendation.baseline_risk, recommendation.predicted_risk)
    all_passed = placebo_ok and sens_ok and recommendation.feasible

    path_str = " -> ".join(causal_paths[0]) if causal_paths else f"{root_var} -> {target_var}"
    spurious_str = (
        ", ".join(
            f"{s.variable} (corr={s.observational_correlation:+.2f}, "
            f"do-effect={s.interventional_risk_reduction:+.1%})"
            for s in spurious
        )
        if spurious
        else "None detected"
    )
    summary = (
        f"Root cause identified: {root_var} via causal pathway [{path_str}]. "
        f"Adjusting {root_var} by {recommendation.delta_pct:+.1f}% "
        f"({recommendation.current_value:.1f} -> {recommendation.target_value:.1f}) "
        f"reduces {target_var} from {recommendation.baseline_risk:.1%} to "
        f"{recommendation.predicted_risk:.1%} (below {recommendation.safety_threshold:.0%} limit). "
        f"Downstream/spurious correlates rejected: {spurious_str}. "
        f"Falsification audit: placebo effect={placebo_eff:.4f} "
        f"({'PASS' if placebo_ok else 'FAIL'}), "
        f"confounder stability={sens_score:.3f} ({'PASS' if sens_ok else 'FAIL'}), "
        f"protective E-value={e_val:.2f} (RR={rr:.3f})."
    )

    return ExplanationReport(
        summary=summary,
        root_cause_variable=root_var,
        target_var=target_var,
        causal_paths=causal_paths,
        spurious_correlates=spurious,
        baseline_risk=recommendation.baseline_risk,
        intervened_risk=recommendation.predicted_risk,
        risk_reduction=recommendation.risk_reduction,
        placebo_effect=placebo_eff,
        placebo_passed=placebo_ok,
        confounder_sensitivity_score=sens_score,
        confounder_mean_effect=sens_mean,
        confounder_std_effect=sens_std,
        confounder_passed=sens_ok,
        risk_ratio=rr,
        e_value=e_val,
        all_checks_passed=all_passed,
    )
