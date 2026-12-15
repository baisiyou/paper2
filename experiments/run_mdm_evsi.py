#!/usr/bin/env python3
"""Validation EVSI / EVPI for METABRIC Platt-NPI vs treat-all/none (± Platt-GBM).

Implements Sadatsafavi et al., Med Decis Making 2025;45:232–244:
  - Beta-binomial algorithm (Table 2; = Bayesian bootstrap for binary outcomes)
  - Optional 4-strategy extension: none / all / Platt-NPI / Platt-GBM

Current information = locked METABRIC test (n=330) with frozen predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_mdm_npi_recal import _apply_platt, _npi_raw_fit  # noqa: E402
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import patient_level_split  # noqa: E402

PAPER = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "outputs" / "mdm_evsi"

PTS = [0.10, 0.15, 0.20]
N_GRID = [100, 200, 330, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
M = 100_000  # MC draws (paper used 1e6; 1e5 is stable for reporting)
PRIOR = 1.0  # Beta(1,1) flat prior on each component
SEED = 7
# Primary reporting scale: net true positives per 10,000 decisions
PER_10K = 10_000


def _counts(y: np.ndarray, p: np.ndarray, pt: float) -> tuple[int, int, int, int]:
    pred = p >= pt
    tp = int(np.sum(pred & (y == 1)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    fp = int(np.sum(pred & (y == 0)))
    return tp, fn, tn, fp


def _nb_from_theta(prev: np.ndarray, se: np.ndarray, sp: np.ndarray, pt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    odds = pt / (1.0 - pt)
    nb0 = np.zeros_like(prev)
    nb1 = prev * se - (1.0 - prev) * (1.0 - sp) * odds
    nb2 = prev - (1.0 - prev) * odds
    return nb0, nb1, nb2


def _evsi_beta_binomial(
    y: np.ndarray,
    p_model: np.ndarray,
    pt: float,
    n_future: int,
    rng: np.random.Generator,
    m: int = M,
    prior: float = PRIOR,
) -> dict:
    """Sadatsafavi Table-2 beta-binomial EVSI for {none, model, treat-all}."""
    tp, fn, tn, fp = _counts(y, p_model, pt)
    # posterior after current sample + flat prior
    a_p, b_p = prior + tp + fn, prior + tn + fp
    a_se, b_se = prior + tp, prior + fn
    a_sp, b_sp = prior + tn, prior + fp

    prev = rng.beta(a_p, b_p, size=m)
    se = rng.beta(a_se, b_se, size=m)
    sp = rng.beta(a_sp, b_sp, size=m)
    nb0, nb1, nb2 = _nb_from_theta(prev, se, sp, pt)
    nb_stack = np.stack([nb0, nb1, nb2], axis=0)  # (3, m)
    nb_truth = nb_stack.max(axis=0)
    enb_current = float(nb_stack.mean(axis=1).max())
    enb_truth = float(nb_truth.mean())
    evpi = enb_truth - enb_current

    # Future sample given θ*
    n_pos = rng.binomial(n_future, prev)
    n_tp = rng.binomial(n_pos, se)
    n_fn = n_pos - n_tp
    n_tn = rng.binomial(n_future - n_pos, sp)
    n_fp = n_future - n_pos - n_tn

    # Updated posterior means (θ+)
    prev_p = (a_p + n_tp + n_fn) / (a_p + b_p + n_future)
    se_p = (a_se + n_tp) / (a_se + b_se + n_tp + n_fn)
    sp_p = (a_sp + n_tn) / (a_sp + b_sp + n_tn + n_fp)
    # guard empty event/non-event draws
    se_p = np.where((n_tp + n_fn) == 0, a_se / (a_se + b_se), se_p)
    sp_p = np.where((n_tn + n_fp) == 0, a_sp / (a_sp + b_sp), sp_p)

    nb0p, nb1p, nb2p = _nb_from_theta(prev_p, se_p, sp_p, pt)
    nb_plus = np.stack([nb0p, nb1p, nb2p], axis=0)
    choice = nb_plus.argmax(axis=0)
    nb_sample = nb_stack[choice, np.arange(m)]
    enb_sample = float(nb_sample.mean())
    evsi = enb_sample - enb_current

    # Current point strategy (for reporting)
    point_nbs = nb_stack.mean(axis=1)
    names = ["none", "model", "all"]
    return {
        "pt": pt,
        "n_future": n_future,
        "ENB_current": enb_current,
        "ENB_truth": enb_truth,
        "ENB_sample": enb_sample,
        "EVPI": max(0.0, evpi),
        "EVSI": max(0.0, evsi),
        "rEVSI": (max(0.0, evsi) / evpi) if evpi > 1e-12 else float("nan"),
        "best_current": names[int(point_nbs.argmax())],
        "counts": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
        "alpha": {"prev": [a_p, b_p], "se": [a_se, b_se], "sp": [a_sp, b_sp]},
    }


def _evsi_bootstrap_two_models(
    y: np.ndarray,
    p_npi: np.ndarray,
    p_gbm: np.ndarray,
    pt: float,
    n_future: int,
    rng: np.random.Generator,
    m: int = 40_000,
) -> dict:
    """Bayesian-bootstrap EVSI with strategies {none, NPI, GBM, treat-all}.

    Uses Dirichlet(1..1) weights (Rubin Bayesian bootstrap). Slightly fewer MC
    draws than beta-binomial because of the four-way comparison.
    """
    n = len(y)
    odds = pt / (1.0 - pt)
    # Precompute case-level contributions for each strategy
    # NB = mean over patients of: I(treat)* (y - (1-y)*odds)
    c_all = y - (1.0 - y) * odds
    c_npi = (p_npi >= pt) * c_all
    c_gbm = (p_gbm >= pt) * c_all
    c_none = np.zeros(n)

    # Draw all Dirichlet weights at once: exponential then normalize
    w = rng.exponential(1.0, size=(m, n))
    w /= w.sum(axis=1, keepdims=True)

    nb_none = (w * c_none).sum(axis=1)
    nb_npi = (w * c_npi).sum(axis=1)
    nb_gbm = (w * c_gbm).sum(axis=1)
    nb_all = (w * c_all).sum(axis=1)
    nb_stack = np.stack([nb_none, nb_npi, nb_gbm, nb_all], axis=0)
    nb_truth = nb_stack.max(axis=0)
    enb_current = float(nb_stack.mean(axis=1).max())
    enb_truth = float(nb_truth.mean())
    evpi = enb_truth - enb_current

    # Future samples: for each MC draw, sample N indices with probs = weights
    # Vectorized approximation: multinomial counts then NB from weighted empirical
    # Exact: loop in chunks
    nb_sample = np.empty(m)
    chunk = 2000
    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        for j in range(start, end):
            idx = rng.choice(n, size=n_future, replace=True, p=w[j])
            # pooled = original + future; use ordinary means on pooled for θ+
            # Equivalent: weighted mean of case contributions on pooled multiset
            # Pool counts: each original case contributes 1; future adds counts
            # Faster: NB+ from empirical mean on concatenated sample
            y_f = y[idx]
            pn_f = p_npi[idx]
            pg_f = p_gbm[idx]
            # concatenate
            y_p = np.concatenate([y, y_f])
            pn_p = np.concatenate([p_npi, pn_f])
            pg_p = np.concatenate([p_gbm, pg_f])
            c_all_p = y_p - (1.0 - y_p) * odds
            nbs = np.array(
                [
                    0.0,
                    float(np.mean((pn_p >= pt) * c_all_p)),
                    float(np.mean((pg_p >= pt) * c_all_p)),
                    float(np.mean(c_all_p)),
                ]
            )
            choice = int(nbs.argmax())
            nb_sample[j] = nb_stack[choice, j]
    enb_sample = float(nb_sample.mean())
    evsi = enb_sample - enb_current
    names = ["none", "npi", "gbm", "all"]
    return {
        "pt": pt,
        "n_future": n_future,
        "ENB_current": enb_current,
        "ENB_truth": enb_truth,
        "ENB_sample": enb_sample,
        "EVPI": max(0.0, evpi),
        "EVSI": max(0.0, evsi),
        "rEVSI": (max(0.0, evsi) / evpi) if evpi > 1e-12 else float("nan"),
        "best_current": names[int(nb_stack.mean(axis=1).argmax())],
        "method": "bayesian_bootstrap_4way",
        "m": m,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = list(cohort.feature_cols)
    splits = patient_level_split(frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])))
    lr_npi, Xn, yn = _npi_raw_fit(frame, splits)
    pred_platt = _apply_platt(lr_npi, Xn, yn, splits["cal"])
    X_tr = frame.loc[splits["train"], feats].to_numpy()
    y_tr = frame.loc[splits["train"], "y"].to_numpy()
    X_cal = frame.loc[splits["cal"], feats].to_numpy()
    y_cal = frame.loc[splits["cal"], "y"].to_numpy()
    bundle = calibrate_predictions(fit_baselines(X_tr, y_tr, seed=7), X_cal, y_cal, method="sigmoid")
    y = frame.loc[splits["test"], "y"].to_numpy(dtype=float)
    p_npi = pred_platt(splits["test"])
    p_gbm = predict_proba_bundle(bundle, frame.loc[splits["test"], feats].to_numpy(), calibrated=True)["gbm"]

    rng = np.random.default_rng(SEED)
    rows_npi = []
    rows_4way = []
    for pt in PTS:
        print(f"=== pt={pt} beta-binomial (NPI vs defaults) ===", flush=True)
        for N in N_GRID:
            r = _evsi_beta_binomial(y, p_npi, pt, N, rng)
            rows_npi.append(r)
            print(
                f"  N={N:5d} EVSI={r['EVSI']:.5f} EVPI={r['EVPI']:.5f} "
                f"rEVSI={r['rEVSI']:.3f} best={r['best_current']}",
                flush=True,
            )
        # 4-way bootstrap at key N (slower)
        print(f"=== pt={pt} bootstrap 4-way (key N) ===", flush=True)
        for N in (1000, 4000):
            r4 = _evsi_bootstrap_two_models(y, p_npi, p_gbm, pt, N, rng, m=8_000)
            rows_4way.append(r4)
            print(
                f"  N={N:5d} EVSI={r4['EVSI']:.5f} EVPI={r4['EVPI']:.5f} "
                f"rEVSI={r4['rEVSI']:.3f} best={r4['best_current']}",
                flush=True,
            )

    payload = {
        "n_current": int(len(y)),
        "prev": float(y.mean()),
        "m_beta": M,
        "prior": PRIOR,
        "pts": PTS,
        "n_grid": N_GRID,
        "per_10k": PER_10K,
        "beta_binomial_npi": rows_npi,
        "bootstrap_4way": rows_4way,
        "note": (
            "Validation EVSI per Sadatsafavi et al. MDM 2025;45:232-244. "
            "Current information = locked METABRIC test with Platt-NPI (and Platt-GBM in 4-way). "
            "Primary scale = EVSI × 10,000 (net TP per 10k decisions). "
            "Hand-edited paper/tables/evsi.tex may supersede auto table; prefer dual-panel figure."
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2))

    # Dual-panel figure (do not overwrite hand-tuned main Table~9)
    colors = {0.10: "#1f4e79", 0.15: "#b85c38", 0.20: "#2f6b4f"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    ax = axes[0]
    for pt in PTS:
        xs, ys, evpi = [], [], None
        for r in rows_npi:
            if abs(r["pt"] - pt) < 1e-9:
                xs.append(r["n_future"])
                ys.append(r["EVSI"] * PER_10K)
                evpi = r["EVPI"] * PER_10K
        ax.plot(xs, ys, color=colors[pt], lw=2.0, label=fr"$p_t={pt:.2f}$")
        ax.axhline(evpi, color=colors[pt], lw=0.9, ls="--", alpha=0.65)
    ax.set_xlabel(r"Future validation $N$")
    ax.set_ylabel(r"EVSI (net TP per $10^{4}$)")
    ax.set_title("A. none / NPI / treat-all")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for pt in PTS:
        xs, ys, evpi, best = [], [], None, ""
        for r in rows_4way:
            if abs(r["pt"] - pt) < 1e-9:
                xs.append(r["n_future"])
                ys.append(r["EVSI"] * PER_10K)
                evpi = r["EVPI"] * PER_10K
                best = r["best_current"]
        ax.plot(xs, ys, color=colors[pt], lw=1.8, marker="o", markersize=6,
                label=fr"$p_t={pt:.2f}$ (best={best})")
        ax.axhline(evpi, color=colors[pt], lw=0.9, ls="--", alpha=0.65)
    ax.set_xlabel(r"Future validation $N$")
    ax.set_ylabel(r"EVSI (net TP per $10^{4}$)")
    ax.set_title("B. none / NPI / GBM / treat-all")
    ax.set_xticks([1000, 4000])
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "evsi_curve.png", dpi=200, bbox_inches="tight")
    print("Wrote", OUT / "summary.json", FIG / "evsi_curve.png",
          "(tables/evsi.tex left as hand-edited dual-block)")


if __name__ == "__main__":
    main()
