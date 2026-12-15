#!/usr/bin/env python3
"""Re-lock METABRIC (no cat_COHORT) and rebuild 200-split NPI↔GBM REPLACE table."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import main as pipeline_main  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.metrics import nll  # noqa: E402

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "metabric"
GAMMA = 0.01
SEED = 7
N_BOOT = 1000
N_RESAMPLES = 200


def _case_nll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _platt(raw_cal, y_cal):
    raw = np.clip(raw_cal, 1e-6, 1 - 1e-6)
    z = np.log(raw / (1 - raw)).reshape(-1, 1)
    pl = LogisticRegression(max_iter=2000, random_state=SEED)
    pl.fit(z, y_cal)

    def apply(raw_x):
        r = np.clip(raw_x, 1e-6, 1 - 1e-6)
        zz = np.log(r / (1 - r)).reshape(-1, 1)
        return pl.predict_proba(zz)[:, 1]

    return apply


def _boot_U(d, gamma=GAMMA, n_boot=N_BOOT, seed=SEED):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    U = float(np.quantile(means, 0.95))
    return U, U < -gamma


def _n_power(mu, sigma, gamma=GAMMA):
    # n ≈ [(z95+z80) sigma / (|mu|-gamma)]^2
    if abs(mu) <= gamma:
        return None
    z = 1.64485 + 0.84162
    return int(math.ceil((z * sigma / (abs(mu) - gamma)) ** 2))


def run_one_replace(frame, feats, splits, seed):
    tr, cal, cert, te = splits["train"], splits["cal"], splits["cert"], splits["test"]
    y = frame["y"].to_numpy(float)
    X = frame[feats].to_numpy(float)
    Xn = frame[["NPI"]].to_numpy(float)

    gbm = GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=seed
    )
    gbm.fit(X[tr], y[tr])
    npi = LogisticRegression(max_iter=2000, random_state=SEED)
    npi.fit(Xn[tr], y[tr])

    gbm_pl = _platt(gbm.predict_proba(X[cal])[:, 1], y[cal])
    npi_pl = _platt(npi.predict_proba(Xn[cal])[:, 1], y[cal])

    p_g_c = gbm_pl(gbm.predict_proba(X[cert])[:, 1])
    p_n_c = npi_pl(npi.predict_proba(Xn[cert])[:, 1])
    p_g_t = gbm_pl(gbm.predict_proba(X[te])[:, 1])
    p_n_t = npi_pl(npi.predict_proba(Xn[te])[:, 1])

    # d = ell_GBM - ell_NPI; authorize GBM replace of NPI if U < -gamma
    d = _case_nll(y[cert], p_g_c) - _case_nll(y[cert], p_n_c)
    U, auth = _boot_U(d, seed=seed)
    delta_te = float(nll(y[te], p_n_t) - nll(y[te], p_g_t))  # NPI - GBM; + favors GBM
    return {
        "U": U,
        "authorize": bool(auth),
        "mean_d": float(d.mean()),
        "sigma": float(d.std(ddof=1)),
        "delta_te": delta_te,
        "n_cert": int(len(cert)),
        "d": d,
    }


def main():
    cfg_path = ROOT / "configs" / "metabric.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    feats = list(cohort.feature_cols)
    assert "cat_COHORT" not in feats, feats
    print(f"features ({len(feats)}): {feats}", flush=True)

    # Archive previous locked summary (may include COHORT-era numbers)
    OUT.mkdir(parents=True, exist_ok=True)
    old = OUT / "summary.json"
    if old.exists():
        arch = OUT / "summary_pre_no_cohort_rerun.json"
        shutil.copy2(old, arch)
        print("archived", arch, flush=True)

    # 1) Full locked pipeline
    print("=== run_pipeline metabric (no COHORT) ===", flush=True)
    sys.argv = ["run_pipeline.py", "--config", str(cfg_path)]
    pipeline_main()
    locked = json.loads((OUT / "summary.json").read_text())
    pl = locked["patient_level"]
    print(
        "LOCKED U_boot=",
        pl.get("U_boot"),
        "ref=",
        pl.get("ref_name"),
        "router=",
        pl.get("router_kind"),
        flush=True,
    )

    # 2) Locked-split NPI↔GBM REPLACE diagnostics + 200 re-splits
    ratios = tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    splits0 = patient_level_split(cohort.frame, seed=int(cfg["seed"]), ratios=ratios)
    assert_patient_level(cohort.frame, splits0)
    locked_rep = run_one_replace(cohort.frame, feats, splits0, seed=int(cfg["seed"]))

    rows = []
    for i in range(N_RESAMPLES):
        seed = 1000 + i * 17
        sp = patient_level_split(cohort.frame, seed=seed, ratios=ratios)
        r = run_one_replace(cohort.frame, feats, sp, seed=seed)
        rows.append({k: r[k] for k in ("U", "authorize", "mean_d", "sigma", "delta_te", "n_cert")})
        if (i + 1) % 20 == 0:
            print(f"re-splits {i+1}/{N_RESAMPLES}", flush=True)

    auth = np.array([r["authorize"] for r in rows], bool)
    deltas = np.array([r["delta_te"] for r in rows], float)
    n_pass = int(auth.sum())
    n_fail = N_RESAMPLES - n_pass
    among_fail = ~auth
    among_pass = auth
    mu_hat = float(np.median(deltas))
    # use locked residual SD for planning (challenger regret scale)
    sigma = float(locked_rep["sigma"])
    # Normal power at mu = -median effect if median>0 favoring GBM on test... 
    # Paper used mu=-0.012 as regret mean (GBM better => negative d). Map: if delta_te=+0.012
    # (NPI-GBM), then mean d ≈ -0.012.
    mu_plan = -abs(mu_hat) if abs(mu_hat) > 1e-6 else -0.012
    power = None
    if abs(mu_plan) > GAMMA:
        # P(U < -gamma) approx with Normal
        from scipy.stats import norm

        n = int(np.median([r["n_cert"] for r in rows]))
        se = sigma / math.sqrt(n)
        z = norm.ppf(0.95)
        # authorize if bar_d + z*se < -gamma
        thresh = -GAMMA - z * se
        power = float(norm.cdf((thresh - mu_plan) / se))

    payload = {
        "features": feats,
        "n_features": len(feats),
        "locked_pipeline": {
            "U_boot": pl.get("U_boot"),
            "ref_name": pl.get("ref_name"),
            "router_kind": pl.get("router_kind"),
            "path": str(OUT / "summary.json"),
        },
        "locked_replace": {
            "U": locked_rep["U"],
            "authorize": locked_rep["authorize"],
            "mean_d": locked_rep["mean_d"],
            "sigma": locked_rep["sigma"],
            "delta_te": locked_rep["delta_te"],
            "n_cert": locked_rep["n_cert"],
        },
        "resplits": {
            "n": N_RESAMPLES,
            "n_pass": n_pass,
            "pass_rate": n_pass / N_RESAMPLES,
            "median_delta_te": mu_hat,
            "mean_delta_te": float(deltas.mean()),
            "n_delta_gt0": int((deltas > 0).sum()),
            "n_delta_gt_gamma": int((deltas > GAMMA).sum()),
            "among_fail_delta_gt0": int((deltas[among_fail] > 0).sum()) if n_fail else 0,
            "among_fail_delta_gt_gamma": int((deltas[among_fail] > GAMMA).sum()) if n_fail else 0,
            "among_pass_delta_lt0": int((deltas[among_pass] < 0).sum()) if n_pass else 0,
            "normal_power_at_mu_plan": power,
            "mu_plan": mu_plan,
            "sigma_locked": sigma,
        },
        "n_plan": [
            {"mu": -0.05, "n80": _n_power(-0.05, sigma)},
            {"mu": -0.03, "n80": _n_power(-0.03, sigma)},
            {"mu": -0.02, "n80": _n_power(-0.02, sigma)},
            {"mu": -0.015, "n80": _n_power(-0.015, sigma)},
            {"mu": -0.012, "n80": _n_power(-0.012, sigma)},
        ],
    }
    out_json = ROOT / "outputs" / "metabric_no_cohort_resplits.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ("locked_pipeline", "locked_replace", "resplits")}, indent=2))

    # Write replace_resplit.tex
    rs = payload["resplits"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{REPLACE over 200 METABRIC re-splits (Platt-NPI vs.\ Platt-GBM;",
        rf"$\gamma{{=}}0.01$; features exclude \texttt{{cat\_COHORT}}).",
        r"Test $\Delta$NLL $=$ NPI$-$GBM (positive favors GBM).",
        r"Training sets overlap across re-splits.}",
        r"\label{tab:replace_resplit}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Quantity (REPLACE: NPI-Platt vs GBM-Platt) & Estimate \\",
        r"\midrule",
        f"Hard pass $U_{{\\mathrm{{Boot}}}}{{<}}{{-}}\\gamma$ & {n_pass}/200 ({n_pass/200:.3f}) \\\\",
        (
            f"Normal-theory power at $\\mu{{=}}{{{rs['mu_plan']:+.3f}}}$ & "
            + (f"${{\\approx}}{rs['normal_power_at_mu_plan']:.3f}$ \\\\" if rs["normal_power_at_mu_plan"] is not None else "--- \\\\")
        ),
        f"Median test $\\Delta$NLL (NPI$-$GBM) & ${rs['median_delta_te']:+.3f}$ \\\\",
        f"Splits with test $\\Delta{{>}}0$ / ${{>}}\\gamma$ & {rs['n_delta_gt0']}/200 / {rs['n_delta_gt_gamma']}/200 \\\\",
        f"Among fail: test $\\Delta{{>}}0$ / ${{>}}\\gamma$ (noise) & {rs['among_fail_delta_gt0']}/{n_fail} / {rs['among_fail_delta_gt_gamma']}/{n_fail} \\\\",
        f"Among pass: test $\\Delta{{<}}0$ (noise) & {rs['among_pass_delta_lt0']}/{n_pass} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (PAPER / "replace_resplit.tex").write_text("\n".join(lines))

    # n_plan.tex
    npl = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Certificate $n$ for 80\% power to authorize REPLACE at $\gamma{=}0.01$",
        rf"under a Normal paired-regret model with $\sigma{{=}}{sigma:.3f}$",
        r"($d_i{=}\ell_{\mathrm{GBM\text{-}Platt}}-\ell_{\mathrm{NPI\text{-}Platt}}$,",
        r"no-\texttt{COHORT} locked certificate).}",
        r"\label{tab:n_plan}",
        r"\begin{tabular}{rr}",
        r"\toprule",
        r"True $\mu$ & $n$ for 80\% power \\",
        r"\midrule",
    ]
    labels = {
        -0.05: "$-0.05$",
        -0.03: "$-0.03$",
        -0.02: "$-0.02$",
        -0.015: "$-0.015$ (near locked test)",
        -0.012: "$-0.012$ (near re-split median)",
    }
    for row in payload["n_plan"]:
        n80 = row["n80"]
        lab = labels[row["mu"]]
        npl.append(f"{lab} & {n80:,} \\\\")
    npl += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "n_plan.tex").write_text("\n".join(npl))
    print("wrote", PAPER / "replace_resplit.tex")
    print("wrote", PAPER / "n_plan.tex")


if __name__ == "__main__":
    main()
