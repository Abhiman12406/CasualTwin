"""Constrained minimal actionable recourse optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from causaltwin.benchmark_data import NodeMetadata
from causaltwin.scm import StructuralCausalModel
from causaltwin.simulator import SimulationConfig, WhatIfSimulator


@dataclass(frozen=True)
class RecourseConfig:
    """Configuration for constrained minimal recourse search."""

    target_var: str = "Failure_Risk"
    safety_threshold: float = 0.20
    horizon_steps: int = 30
    n_rollouts: int = 80
    step_pct: float = 1.0
    max_delta_pct: float = 85.0
    method: str = "auto"  # "auto" | "mpcc" | "grid"
    mpcc_steps: int = 80
    mpcc_lr: float = 0.05
    slew_rate_max_pct: float | None = None
    seed: int | None = 42


@dataclass(frozen=True)
class RecourseCandidate:
    """Evaluated candidate intervention for a single controllable actuator."""

    variable: str
    delta_pct: float
    current_value: float
    target_value: float
    predicted_risk: float
    risk_reduction: float
    feasible: bool


@dataclass
class RecourseRecommendation:
    """Minimal actionable recourse recommendation under safety and controllability bounds."""

    feasible: bool
    variable: str
    interventions: dict[str, float]
    delta_pct: float
    delta_abs: float
    current_value: float
    target_value: float
    baseline_risk: float
    predicted_risk: float
    risk_reduction: float
    safety_threshold: float
    evaluated_candidates: list[RecourseCandidate] = field(default_factory=list)


def _get_controllable_actuators(
    scm: StructuralCausalModel,
    node_metadata: dict[str, NodeMetadata],
    target_var: str,
) -> list[str]:
    """Return variables strictly permitted for intervention."""
    allowed: list[str] = []
    for var in scm.variables:
        if var == target_var:
            continue
        meta = node_metadata.get(var)
        if meta is None:
            continue
        if meta.controllable and meta.role not in {"symptom", "failure"}:
            allowed.append(var)
    return allowed


def _compute_delta_pct(cur_val: float, tgt_val: float) -> float:
    """Compute signed percentage delta, handling near-zero baselines cleanly."""
    if abs(cur_val) > 1e-9:
        return float(((tgt_val - cur_val) / abs(cur_val)) * 100.0)
    return float((tgt_val - cur_val) * 100.0)


def _actuator_bounds(
    var: str,
    cur_val: float,
    meta: NodeMetadata,
    cfg: RecourseConfig,
) -> tuple[float, float]:
    """Compute effective [lo, hi] bounds respecting physical and slew-rate limits."""
    if meta.bounds is not None:
        lo, hi = float(meta.bounds[0]), float(meta.bounds[1])
    else:
        span = max(abs(cur_val), 1.0)
        lo, hi = cur_val - span * (cfg.max_delta_pct / 100.0), cur_val + span * (
            cfg.max_delta_pct / 100.0
        )

    if cfg.slew_rate_max_pct is not None:
        clamped_cur = float(np.clip(cur_val, lo, hi))
        slew_span = max(abs(clamped_cur), (hi - lo) * 0.5, 1e-6) * (cfg.slew_rate_max_pct / 100.0)
        lo = max(lo, clamped_cur - slew_span)
        hi = min(hi, clamped_cur + slew_span)
    return lo, hi


def _optimize_mpcc_subset(
    scm: StructuralCausalModel,
    history: pd.DataFrame | pd.Series | dict[str, float],
    buffers: dict[str, list[float]],
    node_metadata: dict[str, NodeMetadata],
    actuators: list[str],
    cfg: RecourseConfig,
) -> dict[str, float]:
    """Solve gradient-based MPCC over ``actuators`` using differentiable SCM rollout."""
    import torch

    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)

    x0_list = [float(buffers[v][-1]) for v in actuators]
    bounds_list = [
        _actuator_bounds(v, x0_list[i], node_metadata[v], cfg)
        for i, v in enumerate(actuators)
    ]
    spans = [max(hi - lo, abs(x0), 1.0) for (lo, hi), x0 in zip(bounds_list, x0_list, strict=True)]

    # Optimize in normalized delta space z in [-1, 1] scaled by span for well-conditioned Adam
    z = torch.zeros(len(actuators), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([z], lr=cfg.mpcc_lr)
    target_risk = max(0.01, cfg.safety_threshold - 0.025)

    for _ in range(cfg.mpcc_steps):
        opt.zero_grad()
        interventions_t: dict[str, torch.Tensor] = {}
        effort = torch.tensor(0.0, dtype=torch.float32)
        for i, var in enumerate(actuators):
            lo, hi = bounds_list[i]
            raw_u = x0_list[i] + z[i] * spans[i]
            u_clamped = torch.clamp(raw_u, lo, hi)
            interventions_t[var] = u_clamped
            rel_delta = (u_clamped - x0_list[i]) / max(abs(x0_list[i]), spans[i] * 0.5, 1e-6)
            effort = effort + rel_delta**2 + 0.1 * torch.abs(rel_delta)

        final_state = scm.rollout_tensor(
            history=history,
            interventions=interventions_t,
            horizon_steps=cfg.horizon_steps,
        )
        pred_risk = final_state[cfg.target_var]
        risk_violation = torch.relu(pred_risk - target_risk)

        # Downstream safety margin penalty for non-intervened bounded nodes
        downstream_penalty = torch.tensor(0.0, dtype=torch.float32)
        for node, val_t in final_state.items():
            if node in interventions_t or node == cfg.target_var:
                continue
            meta = node_metadata.get(node)
            if meta and meta.bounds is not None:
                n_lo, n_hi = float(meta.bounds[0]), float(meta.bounds[1])
                n_span = max(n_hi - n_lo, 1.0)
                downstream_penalty = downstream_penalty + (
                    torch.relu(n_lo - val_t) + torch.relu(val_t - n_hi)
                ) / n_span

        loss = (
            50.0 * (risk_violation**2)
            + 20.0 * risk_violation
            + 10.0 * downstream_penalty
            + effort
        )
        loss.backward()
        opt.step()

        with torch.no_grad():
            for i in range(len(actuators)):
                lo, hi = bounds_list[i]
                z_lo = (lo - x0_list[i]) / spans[i]
                z_hi = (hi - x0_list[i]) / spans[i]
                z[i].clamp_(z_lo, z_hi)

    with torch.no_grad():
        result: dict[str, float] = {}
        for i, var in enumerate(actuators):
            lo, hi = bounds_list[i]
            val = float((x0_list[i] + z[i] * spans[i]).item())
            result[var] = float(np.clip(val, lo, hi))
        return result


def _recommend_mpcc(
    scm: StructuralCausalModel,
    history: pd.DataFrame | pd.Series | dict[str, float],
    buffers: dict[str, list[float]],
    node_metadata: dict[str, NodeMetadata],
    controllable: list[str],
    baseline_risk: float,
    sim: WhatIfSimulator,
    sim_cfg: SimulationConfig,
    cfg: RecourseConfig,
) -> RecourseRecommendation:
    """Gradient-based Model Predictive Causal Recourse (single + joint actuator)."""
    evaluated: list[RecourseCandidate] = []
    best_single: RecourseCandidate | None = None

    for var in controllable:
        cur_val = float(buffers[var][-1])
        sol = _optimize_mpcc_subset(scm, history, buffers, node_metadata, [var], cfg)
        tgt_val = sol[var]
        mc_res = sim.simulate(history, interventions={var: tgt_val}, config=sim_cfg)
        mc_risk = mc_res.intervened_final_risk
        delta_pct = _compute_delta_pct(cur_val, tgt_val)
        cand = RecourseCandidate(
            variable=var,
            delta_pct=float(delta_pct),
            current_value=cur_val,
            target_value=tgt_val,
            predicted_risk=mc_risk,
            risk_reduction=baseline_risk - mc_risk,
            feasible=mc_risk < cfg.safety_threshold,
        )
        evaluated.append(cand)
        if cand.feasible and (
            best_single is None or abs(cand.delta_pct) < abs(best_single.delta_pct)
        ):
            best_single = cand

    evaluated.sort(key=lambda c: (not c.feasible, abs(c.delta_pct), c.predicted_risk))

    # Also solve joint multi-actuator MPCC if multiple actuators exist or single wasn't feasible
    if best_single is not None and len(controllable) == 1:
        return RecourseRecommendation(
            feasible=True,
            variable=best_single.variable,
            interventions={best_single.variable: best_single.target_value},
            delta_pct=best_single.delta_pct,
            delta_abs=best_single.target_value - best_single.current_value,
            current_value=best_single.current_value,
            target_value=best_single.target_value,
            baseline_risk=baseline_risk,
            predicted_risk=best_single.predicted_risk,
            risk_reduction=best_single.risk_reduction,
            safety_threshold=cfg.safety_threshold,
            evaluated_candidates=evaluated,
        )

    joint_map = _optimize_mpcc_subset(scm, history, buffers, node_metadata, controllable, cfg)
    mc_joint = sim.simulate(history, interventions=joint_map, config=sim_cfg)
    joint_feasible = mc_joint.intervened_final_risk < cfg.safety_threshold

    joint_effort = sum(
        abs(joint_map[v] - float(buffers[v][-1])) / max(abs(float(buffers[v][-1])), 1.0)
        for v in controllable
    )
    if best_single is not None:
        single_effort = abs(best_single.target_value - best_single.current_value) / max(
            abs(best_single.current_value), 1.0
        )
        if not joint_feasible or single_effort <= joint_effort * 1.05:
            return RecourseRecommendation(
                feasible=True,
                variable=best_single.variable,
                interventions={best_single.variable: best_single.target_value},
                delta_pct=best_single.delta_pct,
                delta_abs=best_single.target_value - best_single.current_value,
                current_value=best_single.current_value,
                target_value=best_single.target_value,
                baseline_risk=baseline_risk,
                predicted_risk=best_single.predicted_risk,
                risk_reduction=best_single.risk_reduction,
                safety_threshold=cfg.safety_threshold,
                evaluated_candidates=evaluated,
            )

    primary = max(
        controllable,
        key=lambda v: abs(joint_map[v] - float(buffers[v][-1]))
        / max(abs(float(buffers[v][-1])), 1e-6),
    )
    cur_p = float(buffers[primary][-1])
    tgt_p = joint_map[primary]
    delta_pct_p = _compute_delta_pct(cur_p, tgt_p)
    return RecourseRecommendation(
        feasible=joint_feasible,
        variable=primary,
        interventions=joint_map,
        delta_pct=float(delta_pct_p),
        delta_abs=tgt_p - cur_p,
        current_value=cur_p,
        target_value=tgt_p,
        baseline_risk=baseline_risk,
        predicted_risk=mc_joint.intervened_final_risk,
        risk_reduction=mc_joint.risk_reduction,
        safety_threshold=cfg.safety_threshold,
        evaluated_candidates=evaluated,
    )


def recommend_minimal_recourse(
    scm: StructuralCausalModel,
    history: pd.DataFrame | pd.Series | dict[str, float],
    node_metadata: dict[str, NodeMetadata],
    config: RecourseConfig | None = None,
) -> RecourseRecommendation:
    """Find the minimal-magnitude controllable intervention bringing risk below threshold."""
    cfg = config or RecourseConfig()
    if cfg.target_var not in scm.equations:
        raise ValueError(f"target_var '{cfg.target_var}' not found in SCM.")

    controllable = _get_controllable_actuators(scm, node_metadata, cfg.target_var)
    if not controllable:
        raise ValueError("No controllable actuators available for recourse.")

    buffers = scm.normalize_history(history)
    sim = WhatIfSimulator(scm)
    sim_cfg = SimulationConfig(
        horizon_steps=cfg.horizon_steps,
        n_rollouts=cfg.n_rollouts,
        target_var=cfg.target_var,
        seed=cfg.seed,
    )

    baseline_sim = sim.simulate(history, interventions=None, config=sim_cfg)
    baseline_risk = baseline_sim.baseline_final_risk

    if baseline_risk < cfg.safety_threshold:
        primary = controllable[0]
        cur_val = float(buffers[primary][-1])
        return RecourseRecommendation(
            feasible=True,
            variable=primary,
            interventions={},
            delta_pct=0.0,
            delta_abs=0.0,
            current_value=cur_val,
            target_value=cur_val,
            baseline_risk=baseline_risk,
            predicted_risk=baseline_risk,
            risk_reduction=0.0,
            safety_threshold=cfg.safety_threshold,
            evaluated_candidates=[],
        )

    use_mpcc = cfg.method == "mpcc" or (
        cfg.method == "auto" and getattr(scm, "backend_used", "native") in {"torch", "neural"}
    )
    if use_mpcc:
        return _recommend_mpcc(
            scm=scm,
            history=history,
            buffers=buffers,
            node_metadata=node_metadata,
            controllable=controllable,
            baseline_risk=baseline_risk,
            sim=sim,
            sim_cfg=sim_cfg,
            cfg=cfg,
        )

    magnitudes = np.arange(cfg.step_pct, cfg.max_delta_pct + 1e-9, cfg.step_pct)
    best_feasible: RecourseCandidate | None = None
    best_per_var: dict[str, RecourseCandidate] = {}

    for var in controllable:
        cur_val = float(buffers[var][-1])
        meta = node_metadata[var]
        seen_targets: set[float] = set()
        var_best_fallback: RecourseCandidate | None = None

        for mag in magnitudes:
            found_for_var = False
            for sign in (-1.0, 1.0):
                delta_pct = float(sign * mag)
                if abs(cur_val) > 1e-9:
                    raw_target = cur_val * (1.0 + delta_pct / 100.0)
                    actual_delta_pct = None
                else:
                    span = (meta.bounds[1] - meta.bounds[0]) if meta.bounds is not None else 1.0
                    raw_target = cur_val + span * (delta_pct / 100.0)
                    actual_delta_pct = delta_pct

                if meta.bounds is not None:
                    target_val = float(np.clip(raw_target, meta.bounds[0], meta.bounds[1]))
                else:
                    target_val = float(raw_target)

                rounded_target = round(target_val, 6)
                if rounded_target in seen_targets:
                    continue
                seen_targets.add(rounded_target)

                det_traj = scm.rollout_deterministic(
                    history,
                    horizon_steps=cfg.horizon_steps,
                    interventions={var: target_val},
                )
                det_risk = float(det_traj[cfg.target_var].iloc[-1])

                if actual_delta_pct is None:
                    actual_delta_pct = ((target_val - cur_val) / abs(cur_val)) * 100.0

                if det_risk < cfg.safety_threshold + 0.03:
                    mc_res = sim.simulate(history, interventions={var: target_val}, config=sim_cfg)
                    mc_risk = mc_res.intervened_final_risk
                    is_feasible = mc_risk < cfg.safety_threshold
                    cand = RecourseCandidate(
                        variable=var,
                        delta_pct=actual_delta_pct,
                        current_value=cur_val,
                        target_value=target_val,
                        predicted_risk=mc_risk,
                        risk_reduction=baseline_risk - mc_risk,
                        feasible=is_feasible,
                    )
                    if var_best_fallback is None or mc_risk < var_best_fallback.predicted_risk:
                        var_best_fallback = cand
                    if is_feasible:
                        best_per_var[var] = cand
                        if best_feasible is None or abs(cand.delta_pct) < abs(
                            best_feasible.delta_pct
                        ):
                            best_feasible = cand
                        found_for_var = True
                        break
                else:
                    cand = RecourseCandidate(
                        variable=var,
                        delta_pct=actual_delta_pct,
                        current_value=cur_val,
                        target_value=target_val,
                        predicted_risk=det_risk,
                        risk_reduction=baseline_risk - det_risk,
                        feasible=False,
                    )
                    if var_best_fallback is None or det_risk < var_best_fallback.predicted_risk:
                        var_best_fallback = cand

            if found_for_var:
                break

        if var not in best_per_var and var_best_fallback is not None:
            best_per_var[var] = var_best_fallback

    evaluated = sorted(
        best_per_var.values(),
        key=lambda c: (not c.feasible, abs(c.delta_pct), c.predicted_risk),
    )

    if best_feasible is not None:
        return RecourseRecommendation(
            feasible=True,
            variable=best_feasible.variable,
            interventions={best_feasible.variable: best_feasible.target_value},
            delta_pct=best_feasible.delta_pct,
            delta_abs=best_feasible.target_value - best_feasible.current_value,
            current_value=best_feasible.current_value,
            target_value=best_feasible.target_value,
            baseline_risk=baseline_risk,
            predicted_risk=best_feasible.predicted_risk,
            risk_reduction=best_feasible.risk_reduction,
            safety_threshold=cfg.safety_threshold,
            evaluated_candidates=evaluated,
        )

    # Joint multi-actuator fallback when single-actuator intervention cannot meet threshold
    bounds = []
    x0 = []
    for var in controllable:
        cur_val = float(buffers[var][-1])
        x0.append(cur_val)
        meta = node_metadata[var]
        if meta.bounds is not None:
            bounds.append(meta.bounds)
        else:
            bounds.append((cur_val * 0.15, cur_val * 1.85))

    x0_arr = np.asarray(x0, dtype=float)

    def _joint_objective(u: np.ndarray) -> float:
        int_map = {var: float(val) for var, val in zip(controllable, u, strict=True)}
        det_traj = scm.rollout_deterministic(
            history,
            horizon_steps=cfg.horizon_steps,
            interventions=int_map,
        )
        risk = float(det_traj[cfg.target_var].iloc[-1])
        penalty = max(0.0, risk - cfg.safety_threshold) * 100.0
        rel_shift = float(np.sum(((u - x0_arr) / np.maximum(np.abs(x0_arr), 1e-6)) ** 2))
        return penalty + rel_shift

    opt = minimize(_joint_objective, x0_arr, method="L-BFGS-B", bounds=bounds)
    joint_map = {var: float(val) for var, val in zip(controllable, opt.x, strict=True)}
    mc_joint = sim.simulate(history, interventions=joint_map, config=sim_cfg)

    primary = max(
        controllable,
        key=lambda v: abs(joint_map[v] - float(buffers[v][-1]))
        / max(abs(float(buffers[v][-1])), 1e-6),
    )
    cur_p = float(buffers[primary][-1])
    tgt_p = joint_map[primary]
    delta_pct_p = _compute_delta_pct(cur_p, tgt_p)

    return RecourseRecommendation(
        feasible=mc_joint.intervened_final_risk < cfg.safety_threshold,
        variable=primary,
        interventions=joint_map,
        delta_pct=delta_pct_p,
        delta_abs=tgt_p - cur_p,
        current_value=cur_p,
        target_value=tgt_p,
        baseline_risk=baseline_risk,
        predicted_risk=mc_joint.intervened_final_risk,
        risk_reduction=mc_joint.risk_reduction,
        safety_threshold=cfg.safety_threshold,
        evaluated_candidates=evaluated,
    )
