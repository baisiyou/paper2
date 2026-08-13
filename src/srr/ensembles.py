"""Strong fusion baselines: stacking, simplex mixture-NLL, soft MoE gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


@dataclass
class EnsembleSuite:
    names: list
    stacker: object | None = None
    weights: Dict[str, float] | None = None  # primary: Cal mixture-NLL simplex
    weights_exp: Dict[str, float] | None = None  # unit-temp softmax of expert NLLs
    moe: object | None = None
    weight_diagnostics: Dict[str, float] = field(default_factory=dict)


def _nll(y, p, eps: float = 1e-6):
    p = np.clip(p, eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _exp_nll_weights(y, P, eps: float = 1e-6) -> np.ndarray:
    """Softmax of negative per-expert Cal NLL (unit temperature)."""
    nlls = np.array([_nll(y, P[:, j], eps=eps) for j in range(P.shape[1])])
    logits = -(nlls - nlls.min())
    w = np.exp(logits - logits.max())
    return w / w.sum()


def _simplex_nodes(k: int, n_grid: int) -> np.ndarray:
    """Deterministic barycentric lattice on Δ^{k-1}."""
    if k == 1:
        return np.ones((1, 1))
    if k == 2:
        t = np.linspace(0.0, 1.0, n_grid + 1)
        return np.column_stack([t, 1.0 - t])
    if k != 3:
        raise ValueError(f"simplex grid implemented for K<=3, got K={k}")
    rows = []
    for i in range(n_grid + 1):
        for j in range(n_grid + 1 - i):
            rows.append((i / n_grid, j / n_grid, (n_grid - i - j) / n_grid))
    return np.asarray(rows, dtype=float)


def fit_simplex_nll_weights(
    y: np.ndarray,
    P: np.ndarray,
    *,
    eps: float = 1e-6,
    n_grid: int = 40,
) -> np.ndarray:
    """Minimize Cal mixture NLL over the probability simplex.

    Grid search on a barycentric lattice, then SLSQP polish from the grid
    minimizer, the simplex vertices, uniform, and unit-temperature
    expert-NLL softmax. All starts are deterministic (no RNG).
    """
    y = np.asarray(y, dtype=float)
    P = np.asarray(P, dtype=float)
    k = P.shape[1]

    def obj(w):
        return _nll(y, P @ w, eps=eps)

    candidates = [_simplex_nodes(k, n_grid)]
    eye = np.eye(k)
    candidates.append(eye)
    candidates.append(np.full((1, k), 1.0 / k))
    candidates.append(_exp_nll_weights(y, P, eps=eps).reshape(1, -1))
    W0 = np.vstack(candidates)

    vals = np.array([obj(w) for w in W0])
    best_w = W0[int(np.argmin(vals))].copy()
    best_v = float(vals.min())

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * k
    starts = [best_w, np.full(k, 1.0 / k), _exp_nll_weights(y, P, eps=eps)]
    starts.extend(list(eye))
    for w0 in starts:
        res = minimize(
            obj,
            np.asarray(w0, dtype=float),
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 300, "disp": False},
        )
        w = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
        s = float(w.sum())
        if s <= 0:
            continue
        w = w / s
        v = obj(w)
        if v < best_v:
            best_w, best_v = w, v
    return best_w


def fit_ensembles(
    y_val: np.ndarray,
    probs_val: Dict[str, np.ndarray],
    eom_val,
    seed: int = 7,
    primary: tuple = ("lr", "gbm", "mlp"),
) -> EnsembleSuite:
    names = [n for n in primary if n in probs_val]
    P = np.column_stack([probs_val[n] for n in names])

    # Stacking: logistic meta-learner on base probabilities
    stacker = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    stacker.fit(P, y_val)

    w_exp = _exp_nll_weights(y_val, P)
    w_mix = fit_simplex_nll_weights(y_val, P)
    w_uni = np.full(len(names), 1.0 / len(names))
    weights = {n: float(w_mix[i]) for i, n in enumerate(names)}
    weights_exp = {n: float(w_exp[i]) for i, n in enumerate(names)}
    diag = {
        "cal_nll_simplex": _nll(y_val, P @ w_mix),
        "cal_nll_exp": _nll(y_val, P @ w_exp),
        "cal_nll_uniform": _nll(y_val, P @ w_uni),
        "l1_simplex_vs_uniform": float(np.abs(w_mix - w_uni).sum()),
        "l1_exp_vs_uniform": float(np.abs(w_exp - w_uni).sum()),
        "n_grid": 40,
    }

    # Soft MoE gate: predict mixture weights over models from Z
    Z = np.column_stack(
        [P]
        + [
            eom_val[c].to_numpy(dtype=float)
            for c in ("u_entropy", "v_cross", "f_unc", "f_traj", "f_abrupt", "f_disagree", "f_disagree_models")
            if c in eom_val.columns
        ]
    )
    # Hard winner labels on val for gate training (ensemble baseline, not SRR)
    losses = np.column_stack(
        [
            -(y_val * np.log(np.clip(P[:, j], 1e-6, 1 - 1e-6))
              + (1 - y_val) * np.log(np.clip(1 - P[:, j], 1e-6, 1 - 1e-6)))
            for j in range(P.shape[1])
        ]
    )
    y_gate = losses.argmin(axis=1)
    if len(np.unique(y_gate)) > 1 and len(y_val) >= 30:
        moe = GradientBoostingClassifier(
            random_state=seed, n_estimators=100, max_depth=2, learning_rate=0.05
        )
        moe.fit(Z, y_gate)
    else:
        moe = None

    return EnsembleSuite(
        names=names,
        stacker=stacker,
        weights=weights,
        weights_exp=weights_exp,
        moe=moe,
        weight_diagnostics=diag,
    )


def predict_ensembles(
    suite: EnsembleSuite,
    probs: Dict[str, np.ndarray],
    eom,
) -> Dict[str, np.ndarray]:
    names = suite.names
    P = np.column_stack([probs[n] for n in names])
    out = {}
    if suite.stacker is not None:
        out["stacking"] = suite.stacker.predict_proba(P)[:, 1]
    if suite.weights is not None:
        w = np.array([suite.weights[n] for n in names])
        out["weighted_ensemble"] = (P * w).sum(axis=1)
    if suite.moe is not None:
        Z = np.column_stack(
            [P]
            + [
                eom[c].to_numpy(dtype=float)
                for c in (
                    "u_entropy",
                    "v_cross",
                    "f_unc",
                    "f_traj",
                    "f_abrupt",
                    "f_disagree",
                    "f_disagree_models",
                )
                if c in eom.columns
            ]
        )
        if hasattr(suite.moe, "predict_proba"):
            alpha = suite.moe.predict_proba(Z)
            classes = list(suite.moe.classes_)
            mix = np.zeros(len(P))
            for j, cls in enumerate(classes):
                mix += alpha[:, j] * P[:, int(cls)]
            out["moe_gate"] = mix
        else:
            pick = suite.moe.predict(Z)
            out["moe_gate"] = P[np.arange(len(P)), pick]
    return out
