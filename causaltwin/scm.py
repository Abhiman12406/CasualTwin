"""Structural Causal Model (SCM) and Pearl graphical surgery (DoEngine)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

if TYPE_CHECKING:
    from causaltwin.benchmark_data import NodeMetadata


@dataclass(frozen=True)
class SCMConfig:
    """Configuration for Structural Causal Model fitting and inference."""

    ridge_alpha: float = 1e-2
    use_autoregressive: bool = True
    backend: str = "native"  # "native" | "torch" | "neural" | "dowhy" | "auto"
    torch_epochs: int = 200
    torch_lr: float = 0.02
    neural_hidden_dim: int = 24
    neural_weight_decay: float = 1e-4
    seed: int = 42


@dataclass
class StructuralEquation:
    """Fitted structural equation X_i = f_i(PA_i, X_i(t-1)) + U_i."""

    node: str
    parents: list[tuple[str, int]]  # list of (parent_name, lag)
    include_self_lag: bool
    is_probability: bool
    intercept: float
    coefficients: np.ndarray
    feature_names: list[str]
    residual_std: float
    innovation_std: float
    is_root: bool
    neural_module: Any | None = None
    x_mean: np.ndarray | None = None
    x_std: np.ndarray | None = None
    y_mean: float = 0.0
    y_std: float = 1.0


def _is_probability_node(
    node: str,
    series: np.ndarray,
    node_metadata: dict[str, NodeMetadata] | None,
) -> bool:
    """Determine if a node represents a bounded [0, 1] failure/risk probability."""
    if node_metadata and node in node_metadata:
        meta = node_metadata[node]
        if meta.role == "failure" or meta.unit == "prob":
            return bool(np.all((series >= 0.0) & (series <= 1.0)))
    return False


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


class StructuralCausalModel:
    """Fitted Structural Causal Model over a validated causal DAG."""

    def __init__(
        self,
        dag: nx.DiGraph,
        equations: dict[str, StructuralEquation],
        variables: list[str],
        topological_order: list[str],
        max_lag: int,
        node_metadata: dict[str, NodeMetadata] | None = None,
        backend_used: str = "native",
    ) -> None:
        self.dag = dag.copy()
        self.equations = equations
        self.variables = variables
        self.topological_order = topological_order
        self.max_lag = max_lag
        self.node_metadata = node_metadata or {}
        self.backend_used = backend_used

    @classmethod
    def fit(
        cls,
        data: pd.DataFrame,
        dag: nx.DiGraph,
        node_metadata: dict[str, NodeMetadata] | None = None,
        config: SCMConfig | None = None,
    ) -> StructuralCausalModel:
        """Fit structural equations for every node in a validated DAG."""
        if not nx.is_directed_acyclic_graph(dag):
            raise ValueError("Causal graph must be a strict DAG before fitting SCM.")
        if data.empty or len(data) < 10:
            raise ValueError("data must contain at least 10 rows to fit SCM.")

        cfg = config or SCMConfig()
        backend = cfg.backend
        if backend == "dowhy":
            return cls._fit_dowhy_or_raise(data, dag, node_metadata, cfg)
        if backend == "auto":
            try:
                import dowhy  # noqa: F401  # type: ignore[import-not-found]
            except ImportError:
                backend = "native"

        topo_order = [n for n in nx.topological_sort(dag) if n in data.columns]
        if not topo_order:
            raise ValueError("DAG nodes are missing from the supplied DataFrame.")

        max_lag = max(
            [int(dag.edges[u, v].get("lag", 0)) for u, v in dag.edges]
            + [1 if cfg.use_autoregressive else 0]
        )
        max_lag = min(max_lag, max(1, len(data) // 10))
        start_idx = max_lag

        values = {node: data[node].to_numpy(dtype=float) for node in topo_order}
        equations: dict[str, StructuralEquation] = {}

        for node in topo_order:
            y_raw = values[node]
            is_prob = _is_probability_node(node, y_raw, node_metadata)
            y_target = _logit(y_raw[start_idx:]) if is_prob else y_raw[start_idx:]

            parents = sorted(
                [
                    (p, min(int(dag.edges[p, node].get("lag", 0)), start_idx))
                    for p in dag.predecessors(node)
                    if p in values
                ],
                key=lambda item: (item[1], item[0]),
            )

            diffs = np.diff(y_raw)
            innovation_std = float(max(np.std(diffs), 1e-4)) if len(diffs) > 0 else 1e-3

            if not parents:
                equations[node] = StructuralEquation(
                    node=node,
                    parents=[],
                    include_self_lag=False,
                    is_probability=is_prob,
                    intercept=float(np.mean(y_target)),
                    coefficients=np.zeros(0, dtype=float),
                    feature_names=[],
                    residual_std=innovation_std,
                    innovation_std=innovation_std,
                    is_root=True,
                )
                continue

            feature_cols: list[np.ndarray] = []
            feature_names: list[str] = []
            for p_name, lag in parents:
                eff_lag = min(lag, start_idx)
                end_idx = len(values[p_name]) - eff_lag
                feature_cols.append(values[p_name][start_idx - eff_lag : end_idx])
                feature_names.append(f"{p_name}_lag{eff_lag}")

            include_self = cfg.use_autoregressive and not is_prob and start_idx >= 1
            if include_self:
                feature_cols.append(y_raw[start_idx - 1 : len(y_raw) - 1])
                feature_names.append(f"{node}_lag1")

            design_x = np.column_stack(feature_cols)

            if backend in {"torch", "neural"}:
                eq = cls._fit_torch_equation(
                    node=node,
                    parents=parents,
                    include_self=include_self,
                    is_prob=is_prob,
                    design_x=design_x,
                    y_target=y_target,
                    feature_names=feature_names,
                    innovation_std=innovation_std,
                    cfg=cfg,
                )
                equations[node] = eq
            else:
                model = Ridge(alpha=cfg.ridge_alpha)
                model.fit(design_x, y_target)
                preds = model.predict(design_x)
                residuals = y_target - preds
                res_std = float(max(np.std(residuals), 1e-4))
                equations[node] = StructuralEquation(
                    node=node,
                    parents=parents,
                    include_self_lag=include_self,
                    is_probability=is_prob,
                    intercept=float(model.intercept_),
                    coefficients=np.asarray(model.coef_, dtype=float),
                    feature_names=feature_names,
                    residual_std=res_std,
                    innovation_std=innovation_std,
                    is_root=False,
                )

        return cls(
            dag=dag,
            equations=equations,
            variables=topo_order,
            topological_order=topo_order,
            max_lag=max_lag,
            node_metadata=node_metadata,
            backend_used=backend if backend in {"torch", "neural"} else "native",
        )

    @staticmethod
    def _fit_torch_equation(
        node: str,
        parents: list[tuple[str, int]],
        include_self: bool,
        is_prob: bool,
        design_x: np.ndarray,
        y_target: np.ndarray,
        feature_names: list[str],
        innovation_std: float,
        cfg: SCMConfig,
    ) -> StructuralEquation:
        """Fit an invertible additive-noise Residual-MLP structural equation."""
        import torch
        import torch.nn as nn

        torch.manual_seed(cfg.seed)
        x_mean = design_x.mean(axis=0)
        x_std = np.where(design_x.std(axis=0) < 1e-6, 1.0, design_x.std(axis=0))
        y_mean = float(np.mean(y_target))
        y_std = float(max(np.std(y_target), 1e-6))

        x_norm = (design_x - x_mean) / x_std
        y_norm = (y_target - y_mean) / y_std

        in_dim = design_x.shape[1]
        h_dim = max(8, int(cfg.neural_hidden_dim))

        class _ResidualStructuralNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.skip = nn.Linear(in_dim, 1)
                self.mlp = nn.Sequential(
                    nn.Linear(in_dim, h_dim),
                    nn.Tanh(),
                    nn.Linear(h_dim, 1),
                )
                # Initialize residual branch small so training starts near linear stability
                nn.init.zeros_(self.mlp[-1].weight)
                nn.init.zeros_(self.mlp[-1].bias)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.skip(x) + self.mlp(x)

        model = _ResidualStructuralNet()
        opt = torch.optim.Adam(
            model.parameters(),
            lr=cfg.torch_lr,
            weight_decay=cfg.neural_weight_decay,
        )
        loss_fn = nn.MSELoss()

        x_t = torch.tensor(x_norm, dtype=torch.float32)
        y_t = torch.tensor(y_norm[:, None], dtype=torch.float32)
        for _ in range(cfg.torch_epochs):
            opt.zero_grad()
            loss = loss_fn(model(x_t), y_t)
            loss.backward()
            opt.step()

        model.eval()
        model.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            preds_norm = model(x_t).squeeze(-1).numpy()
            preds = y_mean + y_std * preds_norm
            w_norm = model.skip.weight.squeeze(0).numpy()
            b_norm = float(model.skip.bias.item())

        # Linear skip-branch coefficients retained for inspection/backward compatibility
        coef = (w_norm * y_std) / x_std
        intercept = float(y_mean + y_std * b_norm - np.sum(coef * x_mean))
        res_std = float(max(np.std(y_target - preds), 1e-4))
        return StructuralEquation(
            node=node,
            parents=parents,
            include_self_lag=include_self,
            is_probability=is_prob,
            intercept=intercept,
            coefficients=np.asarray(coef, dtype=float),
            feature_names=feature_names,
            residual_std=res_std,
            innovation_std=innovation_std,
            is_root=False,
            neural_module=model,
            x_mean=x_mean.astype(np.float32),
            x_std=x_std.astype(np.float32),
            y_mean=y_mean,
            y_std=y_std,
        )

    @classmethod
    def _fit_dowhy_or_raise(
        cls,
        data: pd.DataFrame,
        dag: nx.DiGraph,
        node_metadata: dict[str, NodeMetadata] | None,
        cfg: SCMConfig,
    ) -> StructuralCausalModel:
        """Optional DoWhy GCM adapter."""
        import dowhy.gcm as gcm  # type: ignore[import-not-found]

        _ = gcm.StructuralCausalModel(dag)
        return cls.fit(
            data=data,
            dag=dag,
            node_metadata=node_metadata,
            config=SCMConfig(
                ridge_alpha=cfg.ridge_alpha,
                use_autoregressive=cfg.use_autoregressive,
                backend="native",
                seed=cfg.seed,
            ),
        )

    def normalize_history(
        self, history: pd.DataFrame | pd.Series | dict[str, float]
    ) -> dict[str, list[float]]:
        """Convert DataFrame, Series, or state dict into rolling history buffers per variable."""
        needed = self.max_lag + 1
        if isinstance(history, dict):
            return {v: [float(history[v])] * needed for v in self.variables if v in history}
        if isinstance(history, pd.Series):
            return {v: [float(history[v])] * needed for v in self.variables if v in history.index}

        if history.empty:
            raise ValueError("history DataFrame cannot be empty.")
        tail = history.tail(needed)
        buffers: dict[str, list[float]] = {}
        for v in self.variables:
            if v in tail.columns:
                vals = tail[v].to_numpy(dtype=float).tolist()
                while len(vals) < needed:
                    vals.insert(0, vals[0])
                buffers[v] = vals
        return buffers

    def step(
        self,
        buffers: dict[str, list[float]],
        interventions: dict[str, float] | None = None,
        noise: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Advance the SCM by one timestep in topological order under Pearl do-surgery."""
        do_map = interventions or {}
        eps_map = noise or {}
        next_state: dict[str, float] = {}

        for node in self.topological_order:
            if node in do_map:
                next_state[node] = float(do_map[node])
                continue

            eq = self.equations[node]
            eps = float(eps_map.get(node, 0.0))

            if eq.is_root:
                # Persistent baseline state for root actuators/drivers + innovation noise
                val = buffers[node][-1] + eps
                meta = self.node_metadata.get(node)
                if meta and meta.bounds is not None:
                    val = float(np.clip(val, meta.bounds[0], meta.bounds[1]))
                next_state[node] = float(val)
                continue

            feats: list[float] = []
            for p_name, lag in eq.parents:
                if lag == 0:
                    feats.append(next_state[p_name])
                else:
                    eff_lag = min(lag, len(buffers[p_name]))
                    feats.append(buffers[p_name][-eff_lag])

            if eq.include_self_lag:
                feats.append(buffers[node][-1])

            feat_arr = np.asarray(feats, dtype=float)
            if eq.neural_module is not None and eq.x_mean is not None and eq.x_std is not None:
                import torch

                feat_norm = (feat_arr.astype(np.float32) - eq.x_mean) / eq.x_std
                with torch.no_grad():
                    pred_norm = float(
                        eq.neural_module(torch.from_numpy(feat_norm).unsqueeze(0)).item()
                    )
                raw_pred = eq.y_mean + eq.y_std * pred_norm + eps
            else:
                raw_pred = float(eq.intercept + np.dot(eq.coefficients, feat_arr) + eps)

            if eq.is_probability:
                next_state[node] = float(1.0 / (1.0 + np.exp(-np.clip(raw_pred, -20.0, 20.0))))
            else:
                val = float(raw_pred)
                meta = self.node_metadata.get(node)
                if meta and meta.bounds is not None:
                    val = float(np.clip(val, meta.bounds[0], meta.bounds[1]))
                next_state[node] = val

        return next_state

    def step_batch(
        self,
        buffers: dict[str, np.ndarray],
        interventions: dict[str, float] | None = None,
        noise: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Advance a batch of ``n_rollouts`` trajectories by one timestep in topological order."""
        do_map = interventions or {}
        eps_map = noise or {}
        first_buf = next(iter(buffers.values()))
        n_rollouts = int(first_buf.shape[0])
        next_state: dict[str, np.ndarray] = {}

        for node in self.topological_order:
            if node in do_map:
                next_state[node] = np.full(n_rollouts, float(do_map[node]), dtype=float)
                continue

            eq = self.equations[node]
            eps = eps_map.get(node)
            if eps is None:
                eps_arr = np.zeros(n_rollouts, dtype=float)
            else:
                eps_arr = np.asarray(eps, dtype=float)

            if eq.is_root:
                val = buffers[node][:, -1] + eps_arr
                meta = self.node_metadata.get(node)
                if meta and meta.bounds is not None:
                    val = np.clip(val, meta.bounds[0], meta.bounds[1])
                next_state[node] = val.astype(float, copy=False)
                continue

            feats: list[np.ndarray] = []
            for p_name, lag in eq.parents:
                if lag == 0:
                    feats.append(next_state[p_name])
                else:
                    p_buf = buffers[p_name]
                    eff_lag = min(lag, p_buf.shape[1])
                    feats.append(p_buf[:, -eff_lag])

            if eq.include_self_lag:
                feats.append(buffers[node][:, -1])

            design_x = np.column_stack(feats)
            if eq.neural_module is not None and eq.x_mean is not None and eq.x_std is not None:
                import torch

                feat_norm = (design_x.astype(np.float32) - eq.x_mean) / eq.x_std
                with torch.no_grad():
                    pred_norm = eq.neural_module(torch.from_numpy(feat_norm)).squeeze(-1).numpy()
                raw_pred = eq.y_mean + eq.y_std * pred_norm.astype(float) + eps_arr
            else:
                raw_pred = eq.intercept + design_x @ eq.coefficients + eps_arr

            if eq.is_probability:
                next_state[node] = 1.0 / (1.0 + np.exp(-np.clip(raw_pred, -20.0, 20.0)))
            else:
                meta = self.node_metadata.get(node)
                if meta and meta.bounds is not None:
                    raw_pred = np.clip(raw_pred, meta.bounds[0], meta.bounds[1])
                next_state[node] = raw_pred.astype(float, copy=False)

        return next_state

    def rollout_deterministic(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        horizon_steps: int = 30,
        interventions: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        """Roll out deterministic (zero-noise) forward trajectories for ``horizon_steps``."""
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be at least 1.")

        buffers = self.normalize_history(history)
        rows: list[dict[str, float]] = []
        for _ in range(horizon_steps):
            nxt = self.step(buffers, interventions=interventions)
            rows.append(nxt)
            for v, val in nxt.items():
                buffers[v].append(val)
                if len(buffers[v]) > self.max_lag + 1:
                    buffers[v].pop(0)
        return pd.DataFrame(rows, columns=self.variables)

    def rollout_tensor(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        interventions: dict[str, Any],
        horizon_steps: int = 30,
    ) -> dict[str, Any]:
        """Differentiable PyTorch rollout returning final-step tensors."""
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be at least 1.")
        import torch

        raw_buffers = self.normalize_history(history)
        buffers: dict[str, list[torch.Tensor]] = {
            v: [torch.tensor(val, dtype=torch.float32) for val in vals]
            for v, vals in raw_buffers.items()
        }
        int_tensors: dict[str, torch.Tensor] = {
            k: v if isinstance(v, torch.Tensor) else torch.as_tensor(v, dtype=torch.float32)
            for k, v in interventions.items()
        }
        # Pre-convert per-equation numpy arrays once outside the rollout loop
        eq_tensors: dict[str, tuple[torch.Tensor, torch.Tensor] | torch.Tensor] = {}
        for node, eq in self.equations.items():
            if eq.is_root:
                continue
            if eq.neural_module is not None and eq.x_mean is not None and eq.x_std is not None:
                eq_tensors[node] = (
                    torch.tensor(eq.x_mean, dtype=torch.float32),
                    torch.tensor(eq.x_std, dtype=torch.float32),
                )
            else:
                eq_tensors[node] = torch.tensor(eq.coefficients, dtype=torch.float32)

        next_state: dict[str, torch.Tensor] = {}
        for _ in range(horizon_steps):
            next_state = {}
            for node in self.topological_order:
                if node in int_tensors:
                    next_state[node] = int_tensors[node]
                    continue

                eq = self.equations[node]
                if eq.is_root:
                    val = buffers[node][-1]
                    meta = self.node_metadata.get(node)
                    if meta and meta.bounds is not None:
                        val = torch.clamp(val, float(meta.bounds[0]), float(meta.bounds[1]))
                    next_state[node] = val
                    continue

                feats: list[torch.Tensor] = []
                for p_name, lag in eq.parents:
                    if lag == 0:
                        feats.append(next_state[p_name])
                    else:
                        eff_lag = min(lag, len(buffers[p_name]))
                        feats.append(buffers[p_name][-eff_lag])
                if eq.include_self_lag:
                    feats.append(buffers[node][-1])

                feat_vec = torch.stack(feats)
                cached = eq_tensors[node]
                if eq.neural_module is not None and isinstance(cached, tuple):
                    xm, xs = cached
                    pred_norm = eq.neural_module(((feat_vec - xm) / xs).unsqueeze(0)).squeeze()
                    raw_pred = eq.y_mean + eq.y_std * pred_norm
                else:
                    raw_pred = eq.intercept + torch.dot(cached, feat_vec)  # type: ignore[arg-type]

                if eq.is_probability:
                    next_state[node] = torch.sigmoid(torch.clamp(raw_pred, -20.0, 20.0))
                else:
                    meta = self.node_metadata.get(node)
                    if meta and meta.bounds is not None:
                        raw_pred = torch.clamp(
                            raw_pred, float(meta.bounds[0]), float(meta.bounds[1])
                        )
                    next_state[node] = raw_pred

            for v, val in next_state.items():
                buffers[v].append(val)
                if len(buffers[v]) > self.max_lag + 1:
                    buffers[v].pop(0)

        return next_state

    def abduct_noise(self, history: pd.DataFrame) -> dict[str, np.ndarray]:
        """Pearl Level-3 Abduction: invert additive exogenous noise U_i = X_i - f_i(PA_i)."""
        if len(history) <= self.max_lag:
            raise ValueError("history must have more rows than max_lag for noise abduction.")

        start_idx = self.max_lag
        values = {node: history[node].to_numpy(dtype=float) for node in self.variables}
        abduced: dict[str, np.ndarray] = {}

        for node in self.variables:
            eq = self.equations[node]
            y_raw = values[node]
            if eq.is_root:
                abduced[node] = np.diff(y_raw[start_idx - 1 :]) if start_idx >= 1 else np.zeros(
                    len(y_raw) - start_idx
                )
                continue

            y_target = _logit(y_raw[start_idx:]) if eq.is_probability else y_raw[start_idx:]
            feature_cols: list[np.ndarray] = []
            for p_name, lag in eq.parents:
                eff_lag = min(lag, start_idx)
                end_idx = len(values[p_name]) - eff_lag
                feature_cols.append(values[p_name][start_idx - eff_lag : end_idx])
            if eq.include_self_lag:
                feature_cols.append(y_raw[start_idx - 1 : len(y_raw) - 1])
            design_x = np.column_stack(feature_cols)

            if eq.neural_module is not None and eq.x_mean is not None and eq.x_std is not None:
                import torch

                x_norm = (design_x.astype(np.float32) - eq.x_mean) / eq.x_std
                with torch.no_grad():
                    preds_norm = eq.neural_module(torch.from_numpy(x_norm)).squeeze(-1).numpy()
                preds = eq.y_mean + eq.y_std * preds_norm
            else:
                preds = eq.intercept + design_x @ eq.coefficients
            abduced[node] = y_target - preds

        return abduced


@dataclass
class DoResult:
    """Result of executing Pearl's do-calculus intervention on an SCM."""

    interventions: dict[str, float]
    mutilated_dag: nx.DiGraph
    baseline_final: dict[str, float]
    intervened_final: dict[str, float]
    delta: dict[str, float] = field(default_factory=dict)


class DoEngine:
    """Executes Pearl's Level 2 graphical surgery (do-calculus) on a fitted SCM."""

    def __init__(self, scm: StructuralCausalModel) -> None:
        self.scm = scm

    def mutilate_graph(self, interventions: dict[str, float] | None) -> nx.DiGraph:
        """Return mutilated DAG G_{\bar{X}} with all incoming edges to intervened nodes severed."""
        mutilated = self.scm.dag.copy()
        if not interventions:
            return mutilated
        for target in interventions:
            if target in mutilated:
                in_edges = list(mutilated.in_edges(target))
                mutilated.remove_edges_from(in_edges)
        return mutilated

    def do(
        self,
        history: pd.DataFrame | pd.Series | dict[str, float],
        interventions: dict[str, float],
        horizon_steps: int = 30,
    ) -> DoResult:
        """Apply ``do(interventions)`` and compare deterministic horizon outcome vs baseline."""
        unknown = [k for k in interventions if k not in self.scm.equations]
        if unknown:
            raise ValueError(f"Intervention target(s) not in SCM: {unknown}")

        mutilated = self.mutilate_graph(interventions)
        base_traj = self.scm.rollout_deterministic(
            history, horizon_steps=horizon_steps, interventions=None
        )
        int_traj = self.scm.rollout_deterministic(
            history, horizon_steps=horizon_steps, interventions=interventions
        )

        base_final = {col: float(base_traj[col].iloc[-1]) for col in self.scm.variables}
        int_final = {col: float(int_traj[col].iloc[-1]) for col in self.scm.variables}
        delta = {col: int_final[col] - base_final[col] for col in self.scm.variables}
        return DoResult(
            interventions=dict(interventions),
            mutilated_dag=mutilated,
            baseline_final=base_final,
            intervened_final=int_final,
            delta=delta,
        )
