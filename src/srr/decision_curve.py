"""Decision-curve and margin-sweep utilities for routing audits."""

from __future__ import annotations

import numpy as np


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    """Standard binary decision-curve net benefit at threshold ``threshold``.

    Positive prediction iff ``p >= threshold``. Treat-all and treat-none are
    handled by the caller (constant predictions 1 and 0).
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(y)
    if n == 0:
        return float("nan")
    pred = p >= threshold
    tp = float(np.sum(pred & (y >= 0.5)))
    fp = float(np.sum(pred & (y < 0.5)))
    if threshold <= 0.0 or threshold >= 1.0:
        return float("nan")
    harm = threshold / (1.0 - threshold)
    return (tp - fp * harm) / n


def net_benefit_curve(
    y: np.ndarray,
    p: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Net-benefit curve for a probabilistic classifier."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.50, 50)
    thresholds = np.asarray(thresholds, dtype=float)
    nb = np.array([net_benefit(y, p, t) for t in thresholds], dtype=float)
    nb_all = np.full_like(thresholds, float(y.mean()))
    nb_none = np.zeros_like(thresholds)
    return {
        "thresholds": thresholds,
        "model": nb,
        "treat_all": nb_all,
        "treat_none": nb_none,
    }


def max_net_benefit_gain(
    y: np.ndarray,
    p_alt: np.ndarray,
    p_ref: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, float]:
    """Largest net-benefit advantage of ``p_alt`` over ``p_ref`` on Test."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.50, 50)
    thresholds = np.asarray(thresholds, dtype=float)
    alt = net_benefit_curve(y, p_alt, thresholds)
    ref = net_benefit_curve(y, p_ref, thresholds)
    delta = alt["model"] - ref["model"]
    idx = int(np.nanargmax(delta))
    return {
        "max_delta_nb": float(delta[idx]),
        "threshold_at_max": float(thresholds[idx]),
        "delta_nb_at_10pct": float(delta[np.argmin(np.abs(thresholds - 0.10))]),
        "delta_nb_at_20pct": float(delta[np.argmin(np.abs(thresholds - 0.20))]),
    }


def gamma_margin_sweep(
    u_boot: float,
    mean_d: float,
    gammas: np.ndarray,
    *,
    test_delta_nll: float | None = None,
) -> list[dict]:
    """Sweep operational margin γ: pass iff ``U_Boot < -γ``."""
    rows = []
    for g in gammas:
        g = float(g)
        passes = bool(u_boot < -g)
        rows.append(
            {
                "gamma": g,
                "passes": passes,
                "mean_D": float(mean_d),
                "U_boot": float(u_boot),
                "test_delta_nll_if_deploy_srr": test_delta_nll,
            }
        )
    return rows
