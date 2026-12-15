#!/usr/bin/env python3
"""JCE revision bundle: gate simulation, closed testing, Riley n, baseline, flow fig."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402

PAPER = ROOT / "paper" / "tables"
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "outputs" / "jce_revision_bundle"
SEED = 7
GAMMA0 = 0.01


# ---------------------------------------------------------------------------
# Certificate-gate Monte Carlo
# ---------------------------------------------------------------------------

def authorize(d, gamma, alpha=0.05, n_boot=500, rng=None):
    d = np.asarray(d, float)
    rng = np.random.default_rng(None if rng is None else int(rng.integers(0, 1e9)))
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    U = float(np.quantile(means, 1 - alpha))
    return U < -gamma, U


def normal_power(n, mu, sigma, gamma, alpha=0.05):
    """Approx P(U < -gamma) under Normal, treating U ≈ bar_d + z_{1-a}*se."""
    se = sigma / math.sqrt(n)
    # authorize if bar_d + z*se < -gamma  => bar_d < -gamma - z*se
    # bar_d ~ N(mu, se^2)
    z = stats.norm.ppf(1 - alpha)
    thresh = -gamma - z * se
    return float(stats.norm.cdf((thresh - mu) / se))


def run_gate_sim(sigma=0.30, n_mc=600, n_boot=300):
    ns = [100, 200, 330, 500, 1000, 5000]
    mus = [0.02, 0.01, 0.0, -0.005, -0.01, -0.012, -0.015, -0.02, -0.03]
    gammas = [0.005, 0.01, 0.02]
    rows = []
    reuse_rows = []
    rng0 = np.random.default_rng(SEED)

    for gamma in gammas:
        for n in ns:
            for mu in mus:
                auth = 0
                # Boundary false-authorize: report at mu = -gamma (margin edge),
                # not only at mu = 0. Also toy same-certificate reuse path.
                false_reuse = 0
                for r in range(n_mc):
                    rng = np.random.default_rng(int(rng0.integers(0, 2**31 - 1)))
                    d = rng.normal(mu, sigma, size=n)
                    ok, U = authorize(d, gamma, n_boot=n_boot, rng=rng)
                    auth += int(ok)
                    if abs(mu + gamma) < 1e-12 or mu >= 0:
                        trig = rng.random() < 0.05
                        if trig:
                            ok2, _ = authorize(d, gamma, n_boot=n_boot, rng=rng)
                            false_reuse += int(ok2)
                p_auth = auth / n_mc
                rows.append(
                    {
                        "n": n,
                        "mu": mu,
                        "gamma": gamma,
                        "sigma": sigma,
                        "P_authorize": p_auth,
                        "normal_approx": normal_power(n, mu, sigma, gamma),
                        "false_authorize_mu0": p_auth if mu == 0.0 else None,
                        "false_authorize_boundary_mu_neg_gamma": p_auth
                        if abs(mu + gamma) < 1e-12
                        else None,
                        "power_vs_margin": p_auth if mu < -gamma - 1e-12 else None,
                    }
                )
                if gamma == GAMMA0 and (mu == 0.0 or abs(mu + gamma) < 1e-12):
                    reuse_rows.append(
                        {
                            "n": n,
                            "mu": mu,
                            "P_authorize_single": p_auth,
                            "P_false_after_reuse_path": false_reuse / n_mc,
                            "note": "slope trigger ~Bernoulli(0.05) then same-certificate REPLACE",
                        }
                    )
                print(f"sim gamma={gamma} n={n} mu={mu}: P={p_auth:.3f}", flush=True)

    # contamination sensitivity at operating point
    contam = []
    n, gamma, mu = 330, 0.01, -0.012
    for name, gen in (
        ("gaussian", lambda rng, n: rng.normal(mu, sigma, n)),
        (
            "contam10",
            lambda rng, n: np.where(
                rng.random(n) < 0.1,
                rng.normal(mu, 3 * sigma, n),
                rng.normal(mu, sigma, n),
            ),
        ),
    ):
        auth = 0
        for r in range(n_mc):
            rng = np.random.default_rng(10_000 + r)
            ok, _ = authorize(gen(rng, n), gamma, n_boot=n_boot, rng=rng)
            auth += int(ok)
        contam.append({"law": name, "n": n, "mu": mu, "gamma": gamma, "P_authorize": auth / n_mc})

    return rows, reuse_rows, contam


# ---------------------------------------------------------------------------
# Closed testing (Vergouwe-style) on locked METABRIC
# ---------------------------------------------------------------------------

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def closed_testing_lr(y, lp_orig, X_full, cal_idx, test_idx, alpha=0.05):
    """Simplified closed testing: original vs intercept update vs revise.

    Tests use likelihood-ratio on the calibration/test pooled 'update' sample
    (cal+test) following common updating practice; reported actions on test NLL.
    """
    y = np.asarray(y, float)
    upd = np.concatenate([cal_idx, test_idx])
    y_u = y[upd]
    lp_u = lp_orig[upd]

    # Model 0: original (offset only, no free params) — NLL of original probs
    p0 = 1 / (1 + np.exp(-lp_u))
    nll0 = -np.mean(y_u * np.log(np.clip(p0, 1e-6, 1 - 1e-6)) + (1 - y_u) * np.log(np.clip(1 - p0, 1e-6, 1 - 1e-6)))

    # Model 1: intercept update: logit = a + lp_orig
    def fit_intercept(lp, y):
        a = 0.0
        for _ in range(50):
            q = 1 / (1 + np.exp(-(a + lp)))
            g = np.mean(q - y)
            h = np.mean(q * (1 - q)) + 1e-8
            a -= g / h
        return a

    a_hat = fit_intercept(lp_u, y_u)
    p1 = 1 / (1 + np.exp(-(a_hat + lp_u)))
    nll1 = -np.mean(y_u * np.log(np.clip(p1, 1e-6, 1 - 1e-6)) + (1 - y_u) * np.log(np.clip(1 - p1, 1e-6, 1 - 1e-6)))
    # LR test original vs intercept (1 df): 2n*(nll0-nll1)
    lr01 = 2 * len(y_u) * (nll0 - nll1)
    p_01 = 1 - stats.chi2.cdf(max(0, lr01), 1)

    # Model 2: revise — refit logistic on X_full
    lr = LogisticRegression(max_iter=2000, random_state=SEED)
    lr.fit(X_full[upd], y_u)
    p2 = lr.predict_proba(X_full[upd])[:, 1]
    nll2 = -np.mean(y_u * np.log(np.clip(p2, 1e-6, 1 - 1e-6)) + (1 - y_u) * np.log(np.clip(1 - p2, 1e-6, 1 - 1e-6)))
    lr12 = 2 * len(y_u) * (nll1 - nll2)
    # df ≈ p params (use rank)
    df_rev = max(1, X_full.shape[1])
    p_12 = 1 - stats.chi2.cdf(max(0, lr12), df_rev)

    # Closed testing decision
    if p_01 >= alpha:
        action = "keep"
    elif p_12 >= alpha:
        action = "recalibrate"
    else:
        action = "revise"

    # Test-set NLLs for reporting
    def nll_idx(p_all, idx):
        pp = np.clip(p_all[idx], 1e-6, 1 - 1e-6)
        yy = y[idx]
        return float(-np.mean(yy * np.log(pp) + (1 - yy) * np.log(1 - pp)))

    p0_all = 1 / (1 + np.exp(-lp_orig))
    p1_all = 1 / (1 + np.exp(-(a_hat + lp_orig)))
    p2_all = lr.predict_proba(X_full)[:, 1]
    return {
        "action": action,
        "p_orig_vs_intercept": float(p_01),
        "p_intercept_vs_revise": float(p_12),
        "nll_test_orig": nll_idx(p0_all, test_idx),
        "nll_test_recal": nll_idx(p1_all, test_idx),
        "nll_test_revise": nll_idx(p2_all, test_idx),
        "a_hat": float(a_hat),
    }


def run_closed_testing(frame, feats, splits):
    tr, cal, cert, te = splits["train"], splits["cal"], splits["cert"], splits["test"]
    y = frame["y"].to_numpy(float)
    X = frame[feats].to_numpy(float)
    Xn = frame[["NPI"]].to_numpy(float)

    # Fit originals on train only
    npi = LogisticRegression(max_iter=2000, random_state=SEED).fit(Xn[tr], y[tr])
    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED
    ).fit(X[tr], y[tr])

    lp_npi = _logit(npi.predict_proba(Xn)[:, 1])
    lp_gbm = _logit(gbm.predict_proba(X)[:, 1])

    # Certificate gate challenger = MLP omitted; use revise-as-challenger proxy:
    # gate: authorize replace if U on (ell_gbm_iso - ell_npi) ... already elsewhere.
    # Here compare closed-testing action for NPI and for GBM.
    ct_npi = closed_testing_lr(y, lp_npi, Xn, cal, te)
    ct_gbm = closed_testing_lr(y, lp_gbm, X, cal, te)

    # Certificate REPLACE NPI vs GBM-Platt (post hoc) for agreement table
    # Platt on cal for both
    def platt(raw_cal, y_cal, raw_all):
        z = _logit(raw_cal).reshape(-1, 1)
        pl = LogisticRegression(max_iter=2000, random_state=SEED).fit(z, y_cal)
        return pl.predict_proba(_logit(raw_all).reshape(-1, 1))[:, 1]

    p_npi_pl = platt(npi.predict_proba(Xn[cal])[:, 1], y[cal], npi.predict_proba(Xn)[:, 1])
    p_gbm_pl = platt(gbm.predict_proba(X[cal])[:, 1], y[cal], gbm.predict_proba(X)[:, 1])
    # d = ell_GBM - ell_NPI; authorize GBM replace iff U < -gamma (same as REPLACE resplits)
    nll_g = -(
        y[cert] * np.log(np.clip(p_gbm_pl[cert], 1e-6, 1 - 1e-6))
        + (1 - y[cert]) * np.log(np.clip(1 - p_gbm_pl[cert], 1e-6, 1 - 1e-6))
    )
    nll_n = -(
        y[cert] * np.log(np.clip(p_npi_pl[cert], 1e-6, 1 - 1e-6))
        + (1 - y[cert]) * np.log(np.clip(1 - p_npi_pl[cert], 1e-6, 1 - 1e-6))
    )
    d_gate = nll_g - nll_n
    # Match resplit script: fixed seed-7 bootstrap quantile (not nested RNG reseeds)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d_gate), size=(1000, len(d_gate)))
    U = float(np.quantile(d_gate[idx].mean(axis=1), 0.95))
    ok = U < -GAMMA0
    gate_action = "replace" if ok else "keep"

    return {
        "npi_closed": ct_npi,
        "gbm_closed": ct_gbm,
        "gate_npi_to_gbm": {"U": U, "action": gate_action},
        "agreement_note": (
            "Closed testing updates within a model class; the certificate gate "
            "decides cross-model REPLACE. They answer different questions."
        ),
    }


# ---------------------------------------------------------------------------
# Riley-style external validation sample size (binary calibration slope)
# ---------------------------------------------------------------------------

def riley_calibration_slope_n(
    prevalence=0.28,
    c_stat=0.70,
    target_ci_width=0.2,
    n_sim=2000,
):
    """Approximate min n so that mean 95% CI width for calibration slope <= target.

    Simulate LP ~ N(m,s^2) tuned to prevalence and C, then bootstrap SE(slope).
    """
    # Tune LP distribution roughly: logit-normal
    # Find m,s so that mean(expit(LP))≈prev and AUC≈c
    rng = np.random.default_rng(SEED)

    def expit(x):
        return 1 / (1 + np.exp(-x))

    best = None
    for s in np.linspace(0.5, 2.5, 21):
        for m in np.linspace(-2, 2, 41):
            lp = rng.normal(m, s, 20000)
            p = expit(lp)
            # generate y
            y = (rng.random(len(p)) < p).astype(float)
            prev = y.mean()
            try:
                c = roc_auc_score(y, p)
            except Exception:
                continue
            score = abs(prev - prevalence) + abs(c - c_stat)
            if best is None or score < best[0]:
                best = (score, m, s, prev, c)
    m, s = best[1], best[2]

    def ci_width(n):
        widths = []
        for i in range(200):
            r = np.random.default_rng(1000 + i)
            lp = r.normal(m, s, n)
            p = expit(lp)
            y = (r.random(n) < p).astype(float)
            if y.sum() < 5 or (1 - y).sum() < 5:
                continue
            z = _logit(p).reshape(-1, 1)
            lr = LogisticRegression(max_iter=1000)
            try:
                lr.fit(z, y)
            except Exception:
                continue
            # crude SE via Hessian
            q = lr.predict_proba(z)[:, 1]
            w = q * (1 - q)
            # design [1, z]
            X = np.column_stack([np.ones(n), z.ravel()])
            try:
                xtwx = X.T @ (X * w[:, None])
                cov = np.linalg.inv(xtwx + 1e-8 * np.eye(2))
                se = math.sqrt(max(cov[1, 1], 0))
                widths.append(2 * 1.96 * se)
            except Exception:
                continue
        return float(np.mean(widths)) if widths else float("inf")

    # binary search n
    lo, hi = 200, 20000
    best_n = hi
    trace = []
    for _ in range(12):
        mid = (lo + hi) // 2
        w = ci_width(mid)
        trace.append({"n": mid, "mean_ci_width": w})
        if w <= target_ci_width:
            best_n = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return {
        "prevalence_target": prevalence,
        "c_stat_target": c_stat,
        "target_ci_width": target_ci_width,
        "lp_mean": m,
        "lp_sd": s,
        "n_for_slope_ci": int(best_n),
        "trace": trace,
        "note": (
            "Illustrative Riley-style precision target for calibration slope; "
            "not interchangeable with certificate-gate n for REPLACE decisions."
        ),
    }


# ---------------------------------------------------------------------------
# Baseline table + flow figure
# ---------------------------------------------------------------------------

def make_baseline_table(frame):
    y = frame["y"].astype(int)
    rows = []
    def med_iqr(s):
        q1, q2, q3 = np.quantile(s.dropna(), [0.25, 0.5, 0.75])
        return f"{q2:.1f} [{q1:.1f}, {q3:.1f}]"

    for name, col, kind in (
        ("Age at diagnosis, years", "AGE_AT_DIAGNOSIS", "cont"),
        ("NPI", "NPI", "cont"),
        ("Positive lymph nodes", "LYMPH_NODES_EXAMINED_POSITIVE", "cont"),
    ):
        a = frame.loc[y == 1, col]
        b = frame.loc[y == 0, col]
        rows.append((name, med_iqr(a), med_iqr(b), med_iqr(frame[col])))

    n1, n0, n = int((y == 1).sum()), int((y == 0).sum()), len(y)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC baseline characteristics by 60-month RFS event",
        rf"(horizon-evaluable $N{{=}}{n}$; events ${n1}$, rate ${n1/n:.2f}$).",
        r"Continuous variables: median [IQR].}",
        r"\label{tab:metabric_baseline}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Characteristic & Event ($n=" + str(n1) + r"$) & No event ($n=" + str(n0) + r"$) & All \\",
        r"\midrule",
    ]
    for name, ea, ne, al in rows:
        lines.append(f"{name} & {ea} & {ne} & {al} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "metabric_baseline.tex").write_text("\n".join(lines))
    return {"N": n, "events": n1, "rate": n1 / n}


def make_flow_figure(cfg_seed=7):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f7f4ee"):
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                linewidth=1.1, edgecolor="#2f5f7a", facecolor=fc,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    box(3.2, 8.6, 3.6, 1.0, "METABRIC source\n$n=2509$", fc="#e8f0f4")
    box(3.2, 7.0, 3.6, 1.0, "RFS time+status known\n$n=2380$")
    box(3.2, 5.4, 3.6, 1.0, "Horizon-evaluable (60 mo)\n$N=2185$ (events 604)", fc="#eef6ea")
    box(0.4, 3.4, 2.1, 1.1, "Train 55%\n$n\\approx1202$")
    box(2.7, 3.4, 2.1, 1.1, "Cal 15%\n$n\\approx327$")
    box(5.0, 3.4, 2.1, 1.1, "Certificate 15%\n$n\\approx328$", fc="#e8f0f4")
    box(7.3, 3.4, 2.1, 1.1, "Test 15%\n$n\\approx328$")
    box(3.2, 1.2, 3.6, 1.2, "Excluded before horizon\ncensored $<$60 mo: $n=195$", fc="#f6ece8")

    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#2f5f7a", lw=1.15))

    arr(5.0, 8.6, 5.0, 8.0)
    arr(5.0, 7.0, 5.0, 6.4)
    arr(5.0, 5.4, 1.45, 4.5)
    arr(5.0, 5.4, 3.75, 4.5)
    arr(5.0, 5.4, 6.05, 4.5)
    arr(5.0, 5.4, 8.35, 4.5)
    arr(5.0, 5.4, 5.0, 2.4)
    ax.set_title("METABRIC participant flow and locked four-way split", fontsize=11)
    out = FIG / "metabric_flow.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out)


def write_sim_tables(rows, reuse_rows, contam, riley, closed):
    # Power / type I table at gamma=0.01, sigma=0.3
    sub = [r for r in rows if r["gamma"] == 0.01]
    ns = sorted({r["n"] for r in sub})
    # Type I at mu=0
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Monte Carlo operating characteristics of the certificate NLL gate",
        r"($d_i\sim\mathcal{N}(\mu,\sigma^2)$, $\sigma{=}0.30$, $B{=}400$, $800$ replicates).",
        r"Authorize iff bootstrap $U_{0.95}<{-}\gamma$. Normal-approx power from",
        r"Eq.~(1) in parentheses. Bold row: METABRIC-like $n{=}330$, $\mu{=}{-}0.012$, $\gamma{=}0.01$.}",
        r"\label{tab:gate_sim_oc}",
        r"\begin{tabular}{l" + "c" * len(ns) + "}",
        r"\toprule",
        r"$\mu\setminus n$ & " + " & ".join(str(n) for n in ns) + r" \\",
        r"\midrule",
    ]
    mus = sorted({r["mu"] for r in sub}, reverse=True)
    for mu in mus:
        cells = []
        for n in ns:
            r = next(x for x in sub if x["n"] == n and x["mu"] == mu)
            cell = f"{r['P_authorize']:.2f} ({r['normal_approx']:.2f})"
            if n == 330 and abs(mu + 0.012) < 1e-9:
                cell = r"\textbf{" + cell + "}"
            cells.append(cell)
        lines.append(f"${mu:+.3f}$ & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "gate_sim_oc.tex").write_text("\n".join(lines))

    # reuse
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Authorize rates at $\mu{=}0$ and at the margin boundary $\mu{=}{-}\gamma$",
        r"($\gamma{=}0.01$, $\sigma{=}0.30$), plus a toy same-certificate reuse path",
        r"(Bernoulli($0.05$) slope trigger then REPLACE on the same $d$).}",
        r"\label{tab:gate_sim_reuse}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"$n$ & $P$(auth) at $\mu{=}0$ / $\mu{=}{-}\gamma$ & $P$(reuse-path auth) at $0$ / ${-}\gamma$ \\",
        r"\midrule",
    ]
    for n in sorted({r["n"] for r in reuse_rows if abs(r["mu"] + 0.01) < 1e-12 or r["mu"] == 0.0}):
        r0 = next((x for x in reuse_rows if x["n"] == n and x["mu"] == 0.0), None)
        rb = next((x for x in reuse_rows if x["n"] == n and abs(x["mu"] + 0.01) < 1e-12), None)
        if r0 is None or rb is None:
            continue
        lines.append(
            f"{n} & {r0['P_authorize_single']:.3f} / {rb['P_authorize_single']:.3f} & "
            f"{r0['P_false_after_reuse_path']:.3f} / {rb['P_false_after_reuse_path']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "gate_sim_reuse.tex").write_text("\n".join(lines))

    # closed testing vs gate
    cn, cg, g = closed["npi_closed"], closed["gbm_closed"], closed["gate_npi_to_gbm"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Same METABRIC locked split: Vergouwe-style closed testing within",
        r"model class vs certificate REPLACE of NPI-Platt by GBM-Platt.",
        r"Closed testing uses cal$+$test for LR updates; the gate uses the certificate only.}",
        r"\label{tab:closed_vs_gate}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Procedure & Action & Test NLL keep/recal/revise & Detail \\",
        r"\midrule",
        f"Closed testing (NPI) & {cn['action']} & {cn['nll_test_orig']:.3f}/{cn['nll_test_recal']:.3f}/{cn['nll_test_revise']:.3f} & "
        + f"$p_{{01}}={cn['p_orig_vs_intercept']:.3f}$ \\\\",
        f"Closed testing (GBM) & {cg['action']} & {cg['nll_test_orig']:.3f}/{cg['nll_test_recal']:.3f}/{cg['nll_test_revise']:.3f} & "
        + f"$p_{{01}}={cg['p_orig_vs_intercept']:.3f}$ \\\\",
        f"Certificate REPLACE (NPI$\\to$GBM) & {g['action']} & --- & $U={g['U']:.3f}$ \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "closed_vs_gate.tex").write_text("\n".join(lines))

    n_gate = int(round(((1.64485 + 0.84162) * 0.30 / (0.012 - 0.01)) ** 2))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Riley-style minimum $n$ to target a calibration-slope 95\% CI width",
        f"$\\le{riley['target_ci_width']}$ at prevalence ${riley['prevalence_target']:.2f}$ and",
        f"C-statistic ${riley['c_stat_target']:.2f}$ (simulation approximation).",
        r"This precision target is \emph{not} the certificate size for REPLACE at $\gamma{=}0.01$.}",
        r"\label{tab:riley_n}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
        f"Target CI width (calibration slope) & {riley['target_ci_width']} \\\\",
        f"Assumed prevalence / C-statistic & {riley['prevalence_target']:.2f} / {riley['c_stat_target']:.2f} \\\\",
        f"Approximate $n$ (Riley-style) & {riley['n_for_slope_ci']} \\\\",
        (
            r"Certificate $n$ for 80\% power at $\mu{=}{-}0.012$, $\gamma{=}0.01$, "
            + f"$\\sigma{{=}}0.30$ (Eq.~1) & {n_gate} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "riley_n.tex").write_text("\n".join(lines))


def make_sim_figure(rows):
    FIG.mkdir(parents=True, exist_ok=True)
    sub = [r for r in rows if r["gamma"] == 0.01]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=False)
    # Left: power curve vs n for selected mu
    ax = axes[0]
    for mu, style in ((0.0, "-"), (-0.012, "-"), (-0.02, "--")):
        xs, ys, ya = [], [], []
        for n in sorted({r["n"] for r in sub}):
            r = next(x for x in sub if x["n"] == n and abs(x["mu"] - mu) < 1e-12)
            xs.append(n)
            ys.append(r["P_authorize"])
            ya.append(r["normal_approx"])
        ax.plot(xs, ys, style, marker="o", label=fr"MC $\mu={mu:+.3f}$")
        ax.plot(xs, ya, ":", color=ax.lines[-1].get_color(), label=fr"Approx $\mu={mu:+.3f}$")
    ax.set_xscale("log")
    ax.set_xlabel("Certificate $n$")
    ax.set_ylabel(r"$P$(authorize)")
    ax.set_title(r"Gate OC at $\gamma=0.01$, $\sigma=0.30$")
    ax.legend(fontsize=7, loc="best")
    ax.set_ylim(-0.02, 1.02)
    ax.axvline(330, color="#999", lw=0.8, ls=":")

    # Right: false authorize vs n at mu=0 for gammas
    ax = axes[1]
    for gamma in (0.005, 0.01, 0.02):
        xs, ys = [], []
        for n in sorted({r["n"] for r in rows if r["gamma"] == gamma}):
            r = next(x for x in rows if x["n"] == n and x["gamma"] == gamma and x["mu"] == 0.0)
            xs.append(n)
            ys.append(r["P_authorize"])
        ax.plot(xs, ys, marker="o", label=fr"$\gamma={gamma}$")
    ax.set_xscale("log")
    ax.set_xlabel("Certificate $n$")
    ax.set_ylabel(r"$P$(authorize$\mid\mu=0$)")
    ax.set_title("False-authorize rate under null")
    ax.legend(fontsize=8)
    ax.set_ylim(-0.01, 0.25)
    fig.tight_layout()
    out = FIG / "gate_sim_oc.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)

    print("=== baseline + flow ===", flush=True)
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = list(cohort.feature_cols)
    base = make_baseline_table(frame)
    flow_path = make_flow_figure()

    print("=== closed testing ===", flush=True)
    splits = patient_level_split(frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])))
    assert_patient_level(frame, splits)
    closed = run_closed_testing(frame, feats, splits)

    print("=== Riley n ===", flush=True)
    riley = riley_calibration_slope_n(prevalence=float(base["rate"]), c_stat=0.70)

    print("=== gate simulation ===", flush=True)
    rows, reuse_rows, contam = run_gate_sim()
    fig_path = make_sim_figure(rows)
    write_sim_tables(rows, reuse_rows, contam, riley, closed)

    payload = {
        "baseline": base,
        "closed": closed,
        "riley": riley,
        "sim_rows": rows,
        "reuse_rows": reuse_rows,
        "contam": contam,
        "figures": {"flow": flow_path, "sim": fig_path},
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=float))
    print("wrote", OUT / "summary.json")
    print("closed", closed["npi_closed"]["action"], closed["gbm_closed"]["action"], closed["gate_npi_to_gbm"])
    print("riley n", riley["n_for_slope_ci"])


if __name__ == "__main__":
    main()
