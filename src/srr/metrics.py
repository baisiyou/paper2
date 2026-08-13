"""Proper scoring metrics and paired bootstrap CIs."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def nll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    acc = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if m.sum() == 0:
            continue
        acc += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(acc)


def summarize(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "nll": nll(y, p),
        "brier": brier(y, p),
        "auroc": _safe_auc(y, p),
        "auprc": _safe_ap(y, p),
        "ece": ece(y, p),
        "n": int(len(y)),
        "event_rate": float(y.mean()),
    }


def evaluate_probs(y: np.ndarray, p: np.ndarray) -> dict:
    return summarize(y, p)


def paired_bootstrap_delta(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    patient_ids: Optional[np.ndarray] = None,
    metric: str = "nll",
    n_boot: int = 2000,
    seed: int = 7,
) -> dict:
    """Delta = metric(a) - metric(b); for NLL, negative means a is better than b."""
    rng = np.random.default_rng(seed)
    fn = nll if metric == "nll" else brier

    if patient_ids is None:
        unique = np.arange(len(y))
        block_index = None
    else:
        unique = np.unique(patient_ids)
        block_index = {pid: np.where(patient_ids == pid)[0] for pid in unique}

    def metric_on(idx):
        return fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx])

    point = fn(y, p_a) - fn(y, p_b)
    deltas = []
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        if block_index is None:
            idx = sampled
        else:
            idx = np.concatenate([block_index[pid] for pid in sampled])
        deltas.append(metric_on(idx))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {
        "delta": float(point),
        "ci95": (float(lo), float(hi)),
        "metric": metric,
        "n_boot": n_boot,
    }


def gap_closed(l_star: float, l_method: float, l_oracle: float) -> float:
    denom = l_star - l_oracle
    if abs(denom) < 1e-12:
        return float("nan")
    return float((l_star - l_method) / denom)
