"""Dynamic time-lagged causal DAG discovery under domain tier and acyclicity constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

if TYPE_CHECKING:
    from causaltwin.benchmark_data import NodeMetadata


@dataclass(frozen=True)
class DiscoveryConfig:
    """Configuration for dynamic time-lagged causal DAG discovery."""

    max_lag: int = 2
    alpha: float = 0.05
    min_abs_corr: float = 0.10
    max_cond_set: int = 3
    method: str = "auto"  # "auto" | "native" | "tigramite" | "dynotears"
    forbidden_edges: tuple[tuple[str, str], ...] = ()
    enforce_tier_order: bool = True
    sink_roles: tuple[str, ...] = ("failure", "symptom")
    dynotears_lambda_w: float = 0.05
    dynotears_lambda_a: float = 0.05
    dynotears_max_iter: int = 8
    dynotears_inner_steps: int = 120
    dynotears_lr: float = 0.03
    dynotears_w_threshold: float = 0.08
    physics_priors: dict[tuple[str, str], float] | None = None
    seed: int = 42


@dataclass(frozen=True)
class DiscoveredEdge:
    """Metadata for a discovered causal edge."""

    source: str
    target: str
    lag: int
    weight: float
    p_value: float
    score: float


@dataclass
class DiscoveryResult:
    """Outputs of dynamic causal DAG discovery."""

    dag: nx.DiGraph
    edges: list[DiscoveredEdge]
    method_used: str
    adjacency_matrix: pd.DataFrame
    correlation_with_target: dict[str, float] = field(default_factory=dict)


def partial_correlation(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute partial Pearson correlation and p-value between ``x`` and ``y`` given ``z``.

    Uses OLS residualization via ``np.linalg.lstsq`` when conditioning variables ``z`` are
    provided, gracefully handling constant vectors and rank-deficient conditioning sets.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    n = len(x_arr)
    if n < 5 or len(y_arr) != n:
        return 0.0, 1.0

    if z is not None and z.size > 0:
        z_arr = np.asarray(z, dtype=float)
        if z_arr.ndim == 1:
            z_arr = z_arr[:, None]
        design = np.column_stack([np.ones(n, dtype=float), z_arr])
        beta_x, _, _, _ = np.linalg.lstsq(design, x_arr, rcond=None)
        beta_y, _, _, _ = np.linalg.lstsq(design, y_arr, rcond=None)
        res_x = x_arr - design @ beta_x
        res_y = y_arr - design @ beta_y
    else:
        res_x = x_arr - np.mean(x_arr)
        res_y = y_arr - np.mean(y_arr)

    std_x = float(np.std(res_x))
    std_y = float(np.std(res_y))
    if std_x < 1e-12 or std_y < 1e-12:
        return 0.0, 1.0

    r_val, p_val = stats.pearsonr(res_x, res_y)
    if not np.isfinite(r_val) or not np.isfinite(p_val):
        return 0.0, 1.0
    return float(r_val), float(p_val)


def _is_edge_allowed(
    source: str,
    target: str,
    node_metadata: dict[str, NodeMetadata] | None,
    config: DiscoveryConfig,
) -> bool:
    """Check domain constraints (forbidden edges, tier ordering, and sink roles)."""
    if source == target:
        return False
    if (source, target) in config.forbidden_edges:
        return False
    if node_metadata is None:
        return True

    src_meta = node_metadata.get(source)
    dst_meta = node_metadata.get(target)
    if src_meta is not None and src_meta.role in config.sink_roles:
        return False
    if config.enforce_tier_order and src_meta is not None and dst_meta is not None:
        if src_meta.tier > dst_meta.tier:
            return False
    return True


def _select_variables(
    data: pd.DataFrame,
    node_metadata: dict[str, NodeMetadata] | None,
    variables: list[str] | None,
) -> list[str]:
    """Select modeled numeric variables in deterministic column order."""
    if variables is not None:
        return [v for v in variables if v in data.columns]

    numeric_cols = [
        c for c in data.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(data[c])
    ]
    if node_metadata is not None:
        meta_cols = [c for c in numeric_cols if c in node_metadata]
        if meta_cols:
            return meta_cols
    return numeric_cols


def _aligned_series(
    values: dict[str, np.ndarray],
    var: str,
    lag: int,
    start_idx: int,
) -> np.ndarray:
    """Return ``values[var]`` shifted by ``lag`` aligned to target slice ``[start_idx:]``."""
    arr = values[var]
    end = len(arr) - lag
    return arr[start_idx - lag : end]


def _compute_target_correlations(
    values: dict[str, np.ndarray],
    variables: list[str],
    target_var: str,
) -> dict[str, float]:
    """Compute observational Pearson correlations between each variable and ``target_var``."""
    if target_var not in values:
        return {}
    y = values[target_var]
    corrs: dict[str, float] = {}
    for var in variables:
        if var == target_var:
            continue
        r_val, _ = partial_correlation(values[var], y, None)
        corrs[var] = float(r_val)
    return corrs


def _prepare_signal(arr: np.ndarray, meta: NodeMetadata | None) -> np.ndarray:
    """Linearize bounded probability failure signals via logit transform for partial correlation."""
    if meta is not None and (meta.role == "failure" or meta.unit == "prob"):
        if np.all((arr >= 0.0) & (arr <= 1.0)):
            clipped = np.clip(arr, 1e-4, 1.0 - 1e-4)
            return np.log(clipped / (1.0 - clipped))
    return arr


def _discover_native(
    data: pd.DataFrame,
    variables: list[str],
    node_metadata: dict[str, NodeMetadata] | None,
    target_var: str,
    config: DiscoveryConfig,
) -> DiscoveryResult:
    """Discover a strict DAG using lagged autoregressive partial correlation tests."""
    n_rows = len(data)
    max_lag = min(max(config.max_lag, 0), max(0, n_rows // 10))
    start_idx = max_lag

    raw_values = {col: data[col].to_numpy(dtype=float) for col in variables}
    values = {
        col: _prepare_signal(raw_values[col], node_metadata.get(col) if node_metadata else None)
        for col in variables
    }

    # Pass 1: Screen every allowed ordered pair (u -> v) across lags 0..max_lag,
    # conditioning on the target's own lag-1 autocorrelation when available.
    screened: dict[tuple[str, str], DiscoveredEdge] = {}
    for target in variables:
        y_target = values[target][start_idx:]
        ar_cond = _aligned_series(values, target, 1, start_idx)[:, None] if max_lag >= 1 else None
        for source in variables:
            if not _is_edge_allowed(source, target, node_metadata, config):
                continue

            best_edge: DiscoveredEdge | None = None
            for lag in range(0, max_lag + 1):
                x_src = _aligned_series(values, source, lag, start_idx)
                cond = ar_cond
                if lag == 0 and max_lag >= 1:
                    src_ar = _aligned_series(values, source, 1, start_idx)[:, None]
                    cond = src_ar if cond is None else np.column_stack([cond, src_ar])

                r_val, p_val = partial_correlation(x_src, y_target, cond)
                abs_r = abs(r_val)
                if p_val <= config.alpha and abs_r >= config.min_abs_corr:
                    if best_edge is None or abs_r > best_edge.score:
                        best_edge = DiscoveredEdge(
                            source=source,
                            target=target,
                            lag=lag,
                            weight=r_val,
                            p_value=p_val,
                            score=abs_r,
                        )
            if best_edge is not None:
                screened[(source, target)] = best_edge

    # Pass 2: Conditional pruning to remove spurious correlates (e.g. Symptom -> Failure
    # once common parent Machine_Temp is conditioned on).
    pruned_edges: list[DiscoveredEdge] = []
    by_target: dict[str, list[DiscoveredEdge]] = {v: [] for v in variables}
    for edge in screened.values():
        by_target[edge.target].append(edge)

    for target, candidates in by_target.items():
        candidates.sort(key=lambda e: (-e.score, e.p_value))
        y_target = values[target][start_idx:]

        for cand in candidates:
            cond_cols: list[np.ndarray] = []
            if max_lag >= 1:
                cond_cols.append(_aligned_series(values, target, 1, start_idx))

            # Condition on stronger candidate parents of `target`, plus any shared
            # tier-earlier candidate drivers of `cand.source`.
            other_parents = [c for c in candidates if c.source != cand.source]
            for other in other_parents[: config.max_cond_set]:
                cond_cols.append(_aligned_series(values, other.source, other.lag, start_idx))

            if len(cond_cols) < config.max_cond_set + 1:
                src_parents = sorted(
                    by_target.get(cand.source, []),
                    key=lambda e: (-e.score, e.p_value),
                )
                for sp in src_parents:
                    if sp.source != target and len(cond_cols) < config.max_cond_set + 1:
                        cond_cols.append(_aligned_series(values, sp.source, sp.lag, start_idx))

            cond_mat = np.column_stack(cond_cols) if cond_cols else None
            x_src = _aligned_series(values, cand.source, cand.lag, start_idx)
            r_val, p_val = partial_correlation(x_src, y_target, cond_mat)
            if p_val <= config.alpha and abs(r_val) >= config.min_abs_corr:
                pruned_edges.append(
                    DiscoveredEdge(
                        source=cand.source,
                        target=cand.target,
                        lag=cand.lag,
                        weight=r_val,
                        p_value=p_val,
                        score=abs(r_val),
                    )
                )

    # Pass 3: Strict DAG assembly sorted by descending effect magnitude
    pruned_edges.sort(key=lambda e: (-e.score, e.p_value, e.lag, e.source, e.target))
    dag = nx.DiGraph()
    for var in variables:
        meta = node_metadata.get(var) if node_metadata else None
        dag.add_node(
            var,
            role=meta.role if meta else "unknown",
            controllable=meta.controllable if meta else False,
            tier=meta.tier if meta else 1,
        )

    accepted_edges: list[DiscoveredEdge] = []
    for edge in pruned_edges:
        if not nx.has_path(dag, edge.target, edge.source):
            dag.add_edge(
                edge.source,
                edge.target,
                lag=edge.lag,
                weight=edge.weight,
                p_value=edge.p_value,
            )
            accepted_edges.append(edge)

    if not nx.is_directed_acyclic_graph(dag):
        raise RuntimeError("Discovered causal graph unexpectedly violated DAG acyclicity.")

    adj = pd.DataFrame(0.0, index=variables, columns=variables, dtype=float)
    for edge in accepted_edges:
        adj.loc[edge.source, edge.target] = edge.weight

    return DiscoveryResult(
        dag=dag,
        edges=accepted_edges,
        method_used="native",
        adjacency_matrix=adj,
        correlation_with_target=_compute_target_correlations(raw_values, variables, target_var),
    )


def _discover_with_tigramite(
    data: pd.DataFrame,
    variables: list[str],
    node_metadata: dict[str, NodeMetadata] | None,
    target_var: str,
    config: DiscoveryConfig,
) -> DiscoveryResult:
    """Optional Tigramite PCMCI+ adapter when ``tigramite`` is installed."""
    from tigramite import data_processing as pp  # type: ignore[import-not-found]
    from tigramite.independence_tests.parcorr import ParCorr  # type: ignore[import-not-found]
    from tigramite.pcmci import PCMCI  # type: ignore[import-not-found]

    values_arr = data[variables].to_numpy(dtype=float)
    dataframe = pp.DataFrame(values_arr, var_names=variables)
    pcmci = PCMCI(dataframe=dataframe, cond_ind_test=ParCorr(significance="analytic"))
    results = pcmci.run_pcmciplus(tau_min=0, tau_max=config.max_lag, pc_alpha=config.alpha)

    val_matrix = results["val_matrix"]
    p_matrix = results["p_matrix"]

    candidates: list[DiscoveredEdge] = []
    for i, src in enumerate(variables):
        for j, dst in enumerate(variables):
            if not _is_edge_allowed(src, dst, node_metadata, config):
                continue
            best_lag = int(np.argmax(np.abs(val_matrix[i, j, :])))
            weight = float(val_matrix[i, j, best_lag])
            p_val = float(p_matrix[i, j, best_lag])
            if p_val <= config.alpha and abs(weight) >= config.min_abs_corr:
                candidates.append(
                    DiscoveredEdge(
                        source=src,
                        target=dst,
                        lag=best_lag,
                        weight=weight,
                        p_value=p_val,
                        score=abs(weight),
                    )
                )

    candidates.sort(key=lambda e: (-e.score, e.p_value))
    dag = nx.DiGraph()
    for var in variables:
        meta = node_metadata.get(var) if node_metadata else None
        dag.add_node(
            var,
            role=meta.role if meta else "unknown",
            controllable=meta.controllable if meta else False,
            tier=meta.tier if meta else 1,
        )

    accepted: list[DiscoveredEdge] = []
    for edge in candidates:
        if not nx.has_path(dag, edge.target, edge.source):
            dag.add_edge(
                edge.source,
                edge.target,
                lag=edge.lag,
                weight=edge.weight,
                p_value=edge.p_value,
            )
            accepted.append(edge)

    adj = pd.DataFrame(0.0, index=variables, columns=variables, dtype=float)
    for edge in accepted:
        adj.loc[edge.source, edge.target] = edge.weight

    values = {col: data[col].to_numpy(dtype=float) for col in variables}
    return DiscoveryResult(
        dag=dag,
        edges=accepted,
        method_used="tigramite",
        adjacency_matrix=adj,
        correlation_with_target=_compute_target_correlations(values, variables, target_var),
    )


@dataclass(frozen=True)
class CausalDriftReport:
    """Structural drift metrics comparing a baseline DAG adjacency against a current window."""

    frobenius_drift: float
    max_edge_drift: float
    drifted_edges: list[tuple[str, str, float]]
    added_edges: list[tuple[str, str]]
    removed_edges: list[tuple[str, str]]
    regime_shift_detected: bool


def detect_causal_drift(
    baseline_adj: pd.DataFrame,
    current_adj: pd.DataFrame,
    threshold: float = 0.25,
    edge_threshold: float = 0.08,
) -> CausalDriftReport:
    """Quantify structural causal matrix drift between baseline and current windows."""
    common = [
        c
        for c in baseline_adj.columns
        if c in current_adj.columns and c in baseline_adj.index and c in current_adj.index
    ]
    if not common:
        return CausalDriftReport(
            frobenius_drift=0.0,
            max_edge_drift=0.0,
            drifted_edges=[],
            added_edges=[],
            removed_edges=[],
            regime_shift_detected=False,
        )

    b = baseline_adj.loc[common, common].to_numpy(dtype=float)
    c = current_adj.loc[common, common].to_numpy(dtype=float)
    diff = c - b
    np.fill_diagonal(diff, 0.0)
    frob = float(np.linalg.norm(diff, ord="fro"))
    max_edge = float(np.max(np.abs(diff)))

    drifted: list[tuple[str, str, float]] = []
    added: list[tuple[str, str]] = []
    removed: list[tuple[str, str]] = []
    for i, src in enumerate(common):
        for j, dst in enumerate(common):
            if i == j:
                continue
            delta = float(diff[i, j])
            if abs(delta) >= edge_threshold:
                drifted.append((src, dst, delta))
            if abs(b[i, j]) < 1e-6 and abs(c[i, j]) >= 1e-6:
                added.append((src, dst))
            elif abs(b[i, j]) >= 1e-6 and abs(c[i, j]) < 1e-6:
                removed.append((src, dst))

    drifted.sort(key=lambda item: -abs(item[2]))
    return CausalDriftReport(
        frobenius_drift=frob,
        max_edge_drift=max_edge,
        drifted_edges=drifted,
        added_edges=added,
        removed_edges=removed,
        regime_shift_detected=bool(frob >= threshold or added or removed),
    )


def _discover_dynotears(
    data: pd.DataFrame,
    variables: list[str],
    node_metadata: dict[str, NodeMetadata] | None,
    target_var: str,
    config: DiscoveryConfig,
) -> DiscoveryResult:
    """Physics-informed differentiable dynamic DAG discovery (PI-DYNOTEARS).

    Solves the continuous Augmented Lagrangian optimization problem:
        min_{W, A} 0.5/N ||X_t - X_t W - sum_k X_{t-k} A_k||_F^2
                   + lambda_w ||W||_1 + lambda_a ||A||_1 + L_physics(W)
        s.t. h(W) = Tr(exp(W o W)) - d = 0, and domain/physics masks.
    """
    import torch

    torch.manual_seed(config.seed)
    n_vars = len(variables)
    max_lag = min(max(0, int(config.max_lag)), max(0, len(data) // 10))
    raw_values = {col: data[col].to_numpy(dtype=float) for col in variables}
    values = {
        col: _prepare_signal(raw_values[col], node_metadata.get(col) if node_metadata else None)
        for col in variables
    }

    mat = np.column_stack([values[col] for col in variables])
    means = mat.mean(axis=0)
    stds = np.where(mat.std(axis=0) < 1e-8, 1.0, mat.std(axis=0))
    mat_norm = (mat - means) / stds

    start_idx = max_lag
    x_curr = torch.tensor(mat_norm[start_idx:], dtype=torch.float32)
    x_lags = [
        torch.tensor(mat_norm[start_idx - lag : len(mat_norm) - lag], dtype=torch.float32)
        for lag in range(1, max_lag + 1)
    ]

    # Build hard domain + physics topological masks
    mask_w_np = np.zeros((n_vars, n_vars), dtype=np.float32)
    mask_a_np = np.zeros((max(1, max_lag), n_vars, n_vars), dtype=np.float32)
    prior_target_np = np.zeros((n_vars, n_vars), dtype=np.float32)
    prior_weight_np = np.zeros((n_vars, n_vars), dtype=np.float32)
    priors = config.physics_priors or {}

    for i, src in enumerate(variables):
        for j, dst in enumerate(variables):
            if i == j or not _is_edge_allowed(src, dst, node_metadata, config):
                continue
            prior_val = priors.get((src, dst))
            if prior_val is not None and prior_val == 0.0:
                continue  # Algebraically barred by physics conservation constraint
            mask_w_np[i, j] = 1.0
            if max_lag > 0:
                mask_a_np[:, i, j] = 1.0
            if prior_val is not None:
                prior_target_np[i, j] = float(prior_val)
                prior_weight_np[i, j] = 1.0

    mask_w = torch.tensor(mask_w_np)
    mask_a = torch.tensor(mask_a_np)
    prior_target = torch.tensor(prior_target_np)
    prior_weight = torch.tensor(prior_weight_np)

    w_param = torch.zeros((n_vars, n_vars), dtype=torch.float32, requires_grad=True)
    a_param = torch.zeros(
        (max(1, max_lag), n_vars, n_vars), dtype=torch.float32, requires_grad=True
    )

    rho = 1.0
    alpha_al = 0.0
    eye_d = float(n_vars)

    for _outer in range(config.dynotears_max_iter):
        opt = torch.optim.Adam([w_param, a_param], lr=config.dynotears_lr)
        for _inner in range(config.dynotears_inner_steps):
            opt.zero_grad()
            w_eff = w_param * mask_w
            pred = x_curr @ w_eff
            if max_lag > 0:
                a_eff = a_param * mask_a
                for lag_idx, x_lag in enumerate(x_lags):
                    pred = pred + x_lag @ a_eff[lag_idx]

            mse = 0.5 * torch.mean((x_curr - pred) ** 2)
            l1 = config.dynotears_lambda_w * torch.sum(torch.abs(w_eff))
            if max_lag > 0:
                l1 = l1 + config.dynotears_lambda_a * torch.sum(torch.abs(a_eff))
            physics_reg = 0.1 * torch.sum(prior_weight * (w_eff - prior_target) ** 2)

            h_val = torch.trace(torch.matrix_exp(w_eff * w_eff)) - eye_d
            aug_lag = alpha_al * h_val + 0.5 * rho * (h_val**2)
            loss = mse + l1 + physics_reg + aug_lag
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w_param, a_param], max_norm=5.0)
            opt.step()

        with torch.no_grad():
            w_eff = w_param * mask_w
            h_num = float((torch.trace(torch.matrix_exp(w_eff * w_eff)) - eye_d).item())
        if h_num < 1e-6:
            break
        alpha_al += rho * h_num
        rho = min(rho * 2.0, 1e4)

    with torch.no_grad():
        w_np = (w_param * mask_w).numpy()
        a_np = (a_param * mask_a).numpy() if max_lag > 0 else np.zeros((0, n_vars, n_vars))

    # Extract strongest edge (lag 0..max_lag) per allowed (src, dst) above threshold
    candidates: list[DiscoveredEdge] = []
    for i, src in enumerate(variables):
        for j, dst in enumerate(variables):
            if i == j or mask_w_np[i, j] == 0.0:
                continue
            best_lag = 0
            best_w = float(w_np[i, j])
            for lag_idx in range(max_lag):
                lag_w = float(a_np[lag_idx, i, j])
                if abs(lag_w) > abs(best_w):
                    best_w = lag_w
                    best_lag = lag_idx + 1

            if abs(best_w) >= config.dynotears_w_threshold:
                x_s = _aligned_series(values, src, best_lag, start_idx)
                y_t = values[dst][start_idx:]
                _, p_val = partial_correlation(x_s, y_t, None)
                candidates.append(
                    DiscoveredEdge(
                        source=src,
                        target=dst,
                        lag=best_lag,
                        weight=best_w,
                        p_value=p_val,
                        score=abs(best_w),
                    )
                )

    candidates.sort(key=lambda e: (-e.score, e.p_value, e.lag, e.source, e.target))
    dag = nx.DiGraph()
    for var in variables:
        meta = node_metadata.get(var) if node_metadata else None
        dag.add_node(
            var,
            role=meta.role if meta else "unknown",
            controllable=meta.controllable if meta else False,
            tier=meta.tier if meta else 1,
        )

    accepted: list[DiscoveredEdge] = []
    for edge in candidates:
        if not nx.has_path(dag, edge.target, edge.source):
            dag.add_edge(
                edge.source,
                edge.target,
                lag=edge.lag,
                weight=edge.weight,
                p_value=edge.p_value,
            )
            accepted.append(edge)

    adj = pd.DataFrame(0.0, index=variables, columns=variables, dtype=float)
    for edge in accepted:
        adj.loc[edge.source, edge.target] = edge.weight

    return DiscoveryResult(
        dag=dag,
        edges=accepted,
        method_used="dynotears",
        adjacency_matrix=adj,
        correlation_with_target=_compute_target_correlations(raw_values, variables, target_var),
    )


def discover_causal_dag(
    data: pd.DataFrame,
    node_metadata: dict[str, NodeMetadata] | None = None,
    variables: list[str] | None = None,
    target_var: str = "Failure_Risk",
    config: DiscoveryConfig | None = None,
) -> DiscoveryResult:
    """Discover a strict time-lagged causal DAG from synchronized telemetry data.

    Supports ``method='native'`` (partial correlation + autoregressive pruning),
    ``method='dynotears'`` (physics-informed differentiable Augmented Lagrangian DAG),
    ``method='tigramite'`` (PCMCI+ when installed), and ``method='auto'``.
    """
    cfg = config or DiscoveryConfig()
    if data.empty or len(data) < 10:
        raise ValueError("data must contain at least 10 rows for causal discovery.")

    selected_vars = _select_variables(data, node_metadata, variables)
    if len(selected_vars) < 2:
        raise ValueError("At least two numeric variables are required for causal discovery.")
    if not np.all(np.isfinite(data[selected_vars].to_numpy(dtype=float))):
        raise ValueError("Input telemetry contains NaN or Inf values.")

    if cfg.method == "dynotears":
        return _discover_dynotears(data, selected_vars, node_metadata, target_var, cfg)
    if cfg.method == "tigramite":
        return _discover_with_tigramite(data, selected_vars, node_metadata, target_var, cfg)
    if cfg.method == "auto":
        try:
            return _discover_with_tigramite(data, selected_vars, node_metadata, target_var, cfg)
        except ImportError:
            return _discover_native(data, selected_vars, node_metadata, target_var, cfg)
    if cfg.method == "native":
        return _discover_native(data, selected_vars, node_metadata, target_var, cfg)

    raise ValueError(f"Unsupported discovery method '{cfg.method}'.")
