"""Multi-horizon Monte Carlo what-if trajectory simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from causaltwin.scm import StructuralCausalModel


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for forward Monte Carlo what-if rollouts."""

    horizon_steps: int = 30
    n_rollouts: int = 100
    target_var: str = "Failure_Risk"
    noise_scale: float = 1.0
    seed: int | None = 42


@dataclass
class TrajectoryStats:
    """Summary trajectory statistics across Monte Carlo rollouts."""

    mean: np.ndarray
    p05: np.ndarray
    p50: np.ndarray
    p95: np.ndarray
    std: np.ndarray


@dataclass
class SimulationResult:
    """Baseline vs. intervened Monte Carlo simulation trajectories and risk summary."""

    horizon_steps: int
    n_rollouts: int
    target_var: str
    interventions: dict[str, float]
    baseline: dict[str, TrajectoryStats]
    intervened: dict[str, TrajectoryStats]
    baseline_final_risk: float
    intervened_final_risk: float
    risk_reduction: float
    relative_risk_ratio: float


def _summarize_rollouts(paths: dict[str, np.ndarray]) -> dict[str, TrajectoryStats]:
    """Compute mean, median, std, and 5th/95th percentile envelopes per variable."""
    summary: dict[str, TrajectoryStats] = {}
    for var, arr in paths.items():
        summary[var] = TrajectoryStats(
            mean=np.mean(arr, axis=0),
            p05=np.percentile(arr, 5.0, axis=0),
            p50=np.percentile(arr, 50.0, axis=0),
            p95=np.percentile(arr, 95.0, axis=0),
            std=np.std(arr, axis=0),
        )
    return summary


class WhatIfSimulator:
    """Monte Carlo forward trajectory simulator backed by a fitted SCM."""

    def __init__(self, scm: StructuralCausalModel) -> None:
        self.scm = scm

    def _run_rollout_ensemble(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        noise_cube: np.ndarray,
        interventions: dict[str, float] | None,
    ) -> dict[str, np.ndarray]:
        """Execute ``n_rollouts`` stochastic rollouts sharing ``noise_cube``."""
        n_rollouts, horizon_steps, _ = noise_cube.shape
        variables = self.scm.variables
        paths = {v: np.zeros((n_rollouts, horizon_steps), dtype=float) for v in variables}

        base_buffers = self.scm.normalize_history(history)
        anchor_values = {v: float(base_buffers[v][-1]) for v in variables}
        do_map = interventions or {}

        full_buffers: dict[str, np.ndarray] = {}
        init_lens: dict[str, int] = {}
        for v in variables:
            init_arr = np.asarray(base_buffers[v], dtype=float)
            buf_len = len(init_arr)
            init_lens[v] = buf_len
            buf = np.empty((n_rollouts, buf_len + horizon_steps), dtype=float)
            buf[:, :buf_len] = init_arr
            full_buffers[v] = buf

        for t in range(horizon_steps):
            step_buffers = {
                v: full_buffers[v][:, t : t + init_lens[v]] for v in variables
            }
            noise_step = {v: noise_cube[:, t, idx] for idx, v in enumerate(variables)}
            nxt = self.scm.step_batch(step_buffers, interventions=interventions, noise=noise_step)
            for v in variables:
                val = nxt[v]
                if v not in do_map and self.scm.equations[v].is_root:
                    val = 0.85 * val + 0.15 * anchor_values[v]
                    meta = self.scm.node_metadata.get(v)
                    if meta and meta.bounds is not None:
                        val = np.clip(val, meta.bounds[0], meta.bounds[1])
                paths[v][:, t] = val
                full_buffers[v][:, init_lens[v] + t] = val

        return paths

    def _build_noise_cube(self, cfg: SimulationConfig) -> np.ndarray:
        rng = np.random.default_rng(cfg.seed)
        variables = self.scm.variables
        noise_cube = np.zeros((cfg.n_rollouts, cfg.horizon_steps, len(variables)), dtype=float)
        for idx, var in enumerate(variables):
            eq = self.scm.equations[var]
            sigma = eq.innovation_std * 0.5 if eq.is_root else eq.residual_std
            noise_cube[:, :, idx] = rng.normal(
                0.0,
                max(sigma * cfg.noise_scale, 1e-6),
                size=(cfg.n_rollouts, cfg.horizon_steps),
            )
        return noise_cube

    def prepare_baseline(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        config: SimulationConfig | None = None,
    ) -> tuple[np.ndarray, dict[str, TrajectoryStats]]:
        """Precompute noise cube and baseline trajectory stats for repeated interventions."""
        cfg = config or SimulationConfig()
        noise_cube = self._build_noise_cube(cfg)
        base_paths = self._run_rollout_ensemble(history, noise_cube, interventions=None)
        return noise_cube, _summarize_rollouts(base_paths)

    def simulate(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        interventions: dict[str, float] | None = None,
        config: SimulationConfig | None = None,
        precomputed_baseline: tuple[np.ndarray, dict[str, TrajectoryStats]] | None = None,
    ) -> SimulationResult:
        """Simulate baseline and intervened Monte Carlo trajectories over ``horizon_steps``."""
        cfg = config or SimulationConfig()
        if cfg.horizon_steps < 1:
            raise ValueError("horizon_steps must be at least 1.")
        if cfg.n_rollouts < 1:
            raise ValueError("n_rollouts must be at least 1.")
        if cfg.target_var not in self.scm.equations:
            raise ValueError(f"target_var '{cfg.target_var}' not found in SCM.")

        do_map = interventions or {}
        unknown = [k for k in do_map if k not in self.scm.equations]
        if unknown:
            raise ValueError(f"Intervention target(s) not in SCM: {unknown}")

        if precomputed_baseline is not None:
            noise_cube, baseline_stats = precomputed_baseline
        else:
            noise_cube = self._build_noise_cube(cfg)
            base_paths = self._run_rollout_ensemble(history, noise_cube, interventions=None)
            baseline_stats = _summarize_rollouts(base_paths)

        int_paths = self._run_rollout_ensemble(history, noise_cube, interventions=do_map)
        intervened_stats = _summarize_rollouts(int_paths)

        base_final = float(baseline_stats[cfg.target_var].mean[-1])
        int_final = float(intervened_stats[cfg.target_var].mean[-1])
        risk_reduction = base_final - int_final
        rr = int_final / max(base_final, 1e-9)

        return SimulationResult(
            horizon_steps=cfg.horizon_steps,
            n_rollouts=cfg.n_rollouts,
            target_var=cfg.target_var,
            interventions=dict(do_map),
            baseline=baseline_stats,
            intervened=intervened_stats,
            baseline_final_risk=base_final,
            intervened_final_risk=int_final,
            risk_reduction=risk_reduction,
            relative_risk_ratio=rr,
        )

    def simulate_delta(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        variable: str,
        delta_pct: float,
        config: SimulationConfig | None = None,
        precomputed_baseline: tuple[np.ndarray, dict[str, TrajectoryStats]] | None = None,
    ) -> SimulationResult:
        """Simulate percentage intervention ``do(variable = current * (1 + delta_pct/100))``."""
        buffers = self.scm.normalize_history(history)
        if variable not in buffers:
            raise ValueError(f"Variable '{variable}' not found in SCM/history.")

        current_val = float(buffers[variable][-1])
        target_val = current_val * (1.0 + delta_pct / 100.0)
        meta = self.scm.node_metadata.get(variable)
        if meta and meta.bounds is not None:
            target_val = float(np.clip(target_val, meta.bounds[0], meta.bounds[1]))

        return self.simulate(
            history,
            interventions={variable: target_val},
            config=config,
            precomputed_baseline=precomputed_baseline,
        )
