"""Right-censored survival utilities for recurrence framing.

Clinical endpoints are time-to-event with censoring. Binary-at-horizon
labels are derived via IPCW-compatible rules; cases censored before the
horizon are not treated as non-events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class SurvivalBundle:
    time: np.ndarray  # follow-up or event time
    event: np.ndarray  # 1 = event observed, 0 = censored
    horizon: float


def parse_status(series) -> np.ndarray:
    """Map cBioPortal-style '0:...' / '1:...' or 0/1 to event indicators."""
    out = []
    for v in series:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(np.nan)
            continue
        s = str(v).strip()
        if s.startswith("1") or s.lower() in {"1", "true", "event", "recurred"}:
            out.append(1.0)
        elif s.startswith("0") or s.lower() in {"0", "false", "censored"}:
            out.append(0.0)
        else:
            try:
                out.append(float(s))
            except ValueError:
                out.append(np.nan)
    return np.asarray(out, dtype=float)


def km_censoring_survival(time: np.ndarray, event: np.ndarray) -> callable:
    """Kaplan–Meier estimate of P(C > t) using censoring as the 'event'."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=float)
    # censoring indicator: 1 if censored
    c = (1.0 - e).astype(float)
    order = np.argsort(t)
    t_s, c_s = t[order], c[order]
    unique_t = np.unique(t_s)
    surv = 1.0
    times = [0.0]
    values = [1.0]
    n = len(t_s)
    i = 0
    while i < n:
        ti = t_s[i]
        at_risk = n - i
        d = 0
        while i < n and t_s[i] == ti:
            d += int(c_s[i] == 1)
            i += 1
        if at_risk > 0 and d > 0:
            surv *= 1.0 - d / at_risk
        times.append(float(ti))
        values.append(float(max(surv, 1e-6)))
    times = np.asarray(times)
    values = np.asarray(values)

    def G(query: np.ndarray | float) -> np.ndarray:
        q = np.atleast_1d(np.asarray(query, dtype=float))
        idx = np.searchsorted(times, q, side="right") - 1
        idx = np.clip(idx, 0, len(values) - 1)
        return values[idx]

    return G


def binary_at_horizon(
    time: np.ndarray,
    event: np.ndarray,
    horizon: float,
) -> dict:
    """Derive horizon binary labels with censoring mask and IPCW weights.

    - y=1 if event observed at time ≤ horizon
    - y=0 if follow-up ≥ horizon without event by horizon
    - evaluable=False if censored before horizon (unknown status at τ)
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    n = len(time)
    finite = np.isfinite(time) & np.isfinite(event)
    y = np.zeros(n, dtype=float)
    evaluable = np.zeros(n, dtype=bool)
    w = np.zeros(n, dtype=float)
    if not finite.any():
        return {
            "y": y,
            "evaluable": evaluable,
            "weight": w,
            "horizon": float(horizon),
            "n_evaluable": 0,
            "n_censored_pre_horizon": n,
            "event_rate_evaluable": float("nan"),
        }
    t_f, e_f = time[finite], event[finite]
    event_by_h = (e_f == 1) & (t_f <= horizon)
    survived_h = t_f >= horizon
    ev_f = event_by_h | survived_h
    y_f = np.zeros(len(t_f), dtype=float)
    y_f[event_by_h] = 1.0
    G = km_censoring_survival(t_f, e_f)
    t_star = np.minimum(t_f, horizon)
    w_f = np.zeros(len(t_f), dtype=float)
    g = np.clip(G(t_star), 1e-3, 1.0)
    w_f[ev_f] = 1.0 / g[ev_f]
    if ev_f.any():
        w_f[ev_f] = w_f[ev_f] / w_f[ev_f].mean()
    y[finite] = y_f
    evaluable[finite] = ev_f
    w[finite] = w_f
    return {
        "y": y,
        "evaluable": evaluable,
        "weight": w,
        "horizon": float(horizon),
        "n_evaluable": int(evaluable.sum()),
        "n_censored_pre_horizon": int((~evaluable).sum()),
        "event_rate_evaluable": float(y[evaluable].mean()) if evaluable.any() else float("nan"),
    }


def weighted_nll(y: np.ndarray, p: np.ndarray, w: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    p = np.clip(p[mask], 1e-6, 1 - 1e-6)
    yy = y[mask]
    ww = w[mask]
    if ww.sum() <= 0:
        return float("nan")
    loss = -(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    return float(np.sum(ww * loss) / np.sum(ww))


def weighted_brier(y: np.ndarray, p: np.ndarray, w: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    ww = w[mask]
    if ww.sum() <= 0:
        return float("nan")
    return float(np.sum(ww * (p[mask] - y[mask]) ** 2) / np.sum(ww))


def fit_discrete_hazard_lr(
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    horizon: float,
    seed: int = 7,
) -> Pipeline:
    """Simple LR on horizon-evaluable binary labels (IPCW training weights)."""
    pack = binary_at_horizon(time, event, horizon)
    mask = pack["evaluable"]
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs", random_state=seed)),
        ]
    )
    # sklearn doesn't take sample_weight on Pipeline.fit easily for all steps;
    # pass to final estimator via fit params when available.
    model.fit(X[mask], pack["y"][mask], clf__sample_weight=pack["weight"][mask])
    return model
