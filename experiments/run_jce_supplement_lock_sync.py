#!/usr/bin/env python3
"""Sync Supplement tables to the no-COHORT lock used in the JCE main text.

Regenerates: npi_recal, basic_perf, eps_gate_sens (no-COHORT), soft_eps_sens,
and empirical σ for n_plan. Other COHORT-era tables are caption-marked by the
caller / remaining tex edits.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.baselines import (  # noqa: E402
    calibrate_predictions,
    fit_baselines,
    predict_proba_bundle,
)
from srr.certify import certify_from_differences  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import patient_level_split  # noqa: E402

OUT = ROOT / "outputs" / "jce_supplement_lock_sync"
PAPER = ROOT / "paper" / "tables"
SEED = 7
GAMMA = 0.01
EPS = 1e-6
N_BOOT = 1000


def case_nll(y, p, eps=EPS):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def gate(d, seed=SEED):
    res = certify_from_differences(
        d, alpha=0.05, n_boot=N_BOOT, seed=seed, method="bootstrap", margin_gamma=GAMMA
    )
    return float(res.mean_D), float(res.U), bool(res.U < -GAMMA)


def platt_fn(raw_cal, y_cal):
    z = np.log(np.clip(raw_cal, EPS, 1 - EPS) / (1 - np.clip(raw_cal, EPS, 1 - EPS))).reshape(-1, 1)
    pl = LogisticRegression(max_iter=2000, random_state=SEED).fit(z, y_cal)

    def apply(raw):
        r = np.clip(raw, EPS, 1 - EPS)
        zz = np.log(r / (1 - r)).reshape(-1, 1)
        return pl.predict_proba(zz)[:, 1]

    return apply


def slope_wald(y, p):
    z = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))).reshape(-1, 1)
    y = np.asarray(y, float)
    lr = LogisticRegression(max_iter=4000, random_state=SEED).fit(z, y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    # crude Wald from IRLS Hessian of intercept+slope logistic
    eta = intercept + slope * z[:, 0]
    q = 1 / (1 + np.exp(-eta))
    w = q * (1 - q)
    X = np.column_stack([np.ones(len(y)), z[:, 0]])
    xtwx = X.T @ (w[:, None] * X) + 1e-8 * np.eye(2)
    try:
        se = float(np.sqrt(np.linalg.inv(xtwx)[1, 1]))
    except np.linalg.LinAlgError:
        se = float("nan")
    lo, hi = slope - 1.96 * se, slope + 1.96 * se
    return intercept, slope, lo, hi


def ece_equal(y, p, bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() == 0:
            continue
        tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def fmt_ci(lo, hi):
    return f"{lo:.2f}, {hi:.2f}"


def main():
    locked = json.loads((ROOT / "outputs" / "metabric" / "summary.json").read_text())
    pl = locked["patient_level"]
    aa = pl["audit_arrays"]
    y_cert = np.asarray(aa["cert"]["y"], float)
    y_te = np.asarray(aa["test"]["y"], float)
    p_iso_c = np.asarray(aa["cert"]["p_ref"], float)
    p_iso_t = np.asarray(aa["test"]["p_ref"], float)
    p_srr_c = np.asarray(aa["cert"]["p_srr"], float)
    p_srr_t = np.asarray(aa["test"]["p_srr"], float)
    soft_names = ("stacking", "weighted_ensemble", "moe_gate")

    cfg = yaml.safe_load((ROOT / "configs" / "metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    feats = [c for c in cohort.feature_cols if c != "cat_COHORT"]
    assert len(feats) == 15, feats
    frame = cohort.frame
    splits = patient_level_split(
        frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    tr, cal, cert, te = splits["train"], splits["cal"], splits["cert"], splits["test"]
    Xtr = frame.loc[tr, feats].to_numpy(float)
    ytr = frame.loc[tr, "y"].to_numpy(float)
    Xcal = frame.loc[cal, feats].to_numpy(float)
    ycal = frame.loc[cal, "y"].to_numpy(float)
    Xcert = frame.loc[cert, feats].to_numpy(float)
    Xte = frame.loc[te, feats].to_numpy(float)
    ycert = frame.loc[cert, "y"].to_numpy(float)
    yte = frame.loc[te, "y"].to_numpy(float)
    assert np.allclose(ycert, y_cert)
    assert np.allclose(yte, y_te)

    base = fit_baselines(Xtr, ytr, seed=SEED)
    bundle_iso = calibrate_predictions(base, Xcal, ycal, method="isotonic")
    iso_te = predict_proba_bundle(bundle_iso, Xte, calibrated=True)["gbm"]
    if not np.allclose(iso_te, p_iso_t, atol=1e-8):
        raise SystemExit("iso GBM mismatch vs locked audit_arrays")

    apply_platt = platt_fn(predict_proba_bundle(base, Xcal, calibrated=False)["gbm"], ycal)
    p_platt_c = apply_platt(predict_proba_bundle(base, Xcert, calibrated=False)["gbm"])
    p_platt_t = apply_platt(predict_proba_bundle(base, Xte, calibrated=False)["gbm"])

    # NPI
    npi_tr = frame.loc[tr, ["NPI"]].to_numpy(float)
    npi_cal = frame.loc[cal, ["NPI"]].to_numpy(float)
    npi_cert = frame.loc[cert, ["NPI"]].to_numpy(float)
    npi_te = frame.loc[te, ["NPI"]].to_numpy(float)
    npi_lr = LogisticRegression(max_iter=2000, random_state=SEED).fit(npi_tr, ytr)
    from sklearn.isotonic import IsotonicRegression

    npi_raw_cal = npi_lr.predict_proba(npi_cal)[:, 1]
    npi_iso = IsotonicRegression(out_of_bounds="clip").fit(npi_raw_cal, ycal)
    p_npi_iso_c = np.asarray(npi_iso.predict(npi_lr.predict_proba(npi_cert)[:, 1]), float)
    p_npi_iso_t = np.asarray(npi_iso.predict(npi_lr.predict_proba(npi_te)[:, 1]), float)
    apply_npi_pl = platt_fn(npi_raw_cal, ycal)
    p_npi_pl_c = apply_npi_pl(npi_lr.predict_proba(npi_cert)[:, 1])
    p_npi_pl_t = apply_npi_pl(npi_lr.predict_proba(npi_te)[:, 1])

    rows_inc = []
    for name, p_c, p_t, d_chal_c in (
        ("GBM isotonic (locked incumbent)", p_iso_c, p_iso_t, p_srr_c),
        ("GBM Platt (one-cycle re-audit)", p_platt_c, p_platt_t, p_srr_c),
        ("NPI isotonic", p_npi_iso_c, p_npi_iso_t, p_iso_c),
        ("NPI Platt", p_npi_pl_c, p_npi_pl_t, p_platt_c),
    ):
        # gate: challenger vs this incumbent. For GBM rows, challenger = router.
        # For NPI rows, challenger = GBM-Platt (REPLACE).
        if "NPI" in name:
            chal_c = p_platt_c
        else:
            chal_c = d_chal_c
        md, U, passes = gate(case_nll(y_cert, chal_c) - case_nll(y_cert, p_c))
        inter, sl, lo, hi = slope_wald(y_cert, p_c)
        act = "replace" if passes else ("Keep after re-audit" if "Platt" in name and "GBM" in name else "keep")
        if "isotonic" in name and "GBM" in name:
            act = "refuse router / recalibrate"
        if "isotonic" in name and "NPI" in name:
            act = "keep (exploratory)"
        if "NPI Platt" in name:
            act = "keep"
        rows_inc.append(
            {
                "name": name,
                "test_nll": float(case_nll(y_te, p_t).mean()),
                "mean_d": md,
                "U": U,
                "pass": passes,
                "slope": sl,
                "slope_lo": lo,
                "slope_hi": hi,
                "action": act,
            }
        )

    # basic perf Platt-NPI vs Platt-GBM
    def perf(p):
        nll = float(case_nll(y_te, p).mean())
        brier = float(np.mean((p - y_te) ** 2))
        auroc = float(roc_auc_score(y_te, p))
        inter, sl, lo, hi = slope_wald(y_te, p)
        return nll, brier, auroc, inter, sl, ece_equal(y_te, p)

    perf_npi = perf(p_npi_pl_t)
    perf_gbm = perf(p_platt_t)

    # clipping / eps for router vs iso GBM
    clip_rows = []
    for eps in (1e-8, 1e-6, 1e-4, 1e-2, 0.02):
        d = case_nll(y_cert, p_srr_c, eps=eps) - case_nll(y_cert, p_iso_c, eps=eps)
        md, U, passes = gate(d)
        clip_rows.append(
            {
                "eps": eps,
                "mean_d": md,
                "max_abs": float(np.max(np.abs(d))),
                "U": U,
                "action": "refuse" if not passes else "pass",
            }
        )

    soft_eps = []
    for eps in (1e-6, 0.01, 0.02):
        for name in soft_names:
            pc = np.asarray(aa["cert"][f"p_{name}"], float)
            d = case_nll(y_cert, pc, eps=eps) - case_nll(y_cert, p_iso_c, eps=eps)
            md, U, passes = gate(d)
            soft_eps.append({"eps": eps, "name": name, "mean_d": md, "U": U, "pass": passes})

    d_replace = case_nll(y_cert, p_platt_c) - case_nll(y_cert, p_npi_pl_c)
    sigma = float(np.std(d_replace, ddof=1))
    md_rep, U_rep, pass_rep = gate(d_replace)
    z = 1.6448536269514722 + 0.8416212335729143
    n_plan = {}
    for mu in (-0.05, -0.03, -0.02, -0.015, -0.012):
        n_plan[mu] = int(np.ceil((z * sigma / (abs(mu) - GAMMA)) ** 2))

    payload = {
        "n_features": len(feats),
        "features": feats,
        "incumbents": rows_inc,
        "perf_npi_platt": {
            "nll": perf_npi[0],
            "brier": perf_npi[1],
            "auroc": perf_npi[2],
            "intercept": perf_npi[3],
            "slope": perf_npi[4],
            "ece": perf_npi[5],
        },
        "perf_gbm_platt": {
            "nll": perf_gbm[0],
            "brier": perf_gbm[1],
            "auroc": perf_gbm[2],
            "intercept": perf_gbm[3],
            "slope": perf_gbm[4],
            "ece": perf_gbm[5],
        },
        "clip_rows": clip_rows,
        "soft_eps": soft_eps,
        "sigma_gbmplatt_minus_npiplatt_cert": sigma,
        "replace_npiplatt_gbmplatt": {"mean_d": md_rep, "U": U_rep, "pass": pass_rep},
        "n_plan": {str(k): v for k, v in n_plan.items()},
        "one_sided_mean_shift": 2 / 327 * float(-np.log(EPS)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    # --- write tex ---
    def act_tex(row):
        if row["pass"]:
            return "replace"
        return row["action"]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{METABRIC incumbents and protocol actions on the no-\texttt{COHORT}",
        r"lock (bootstrap seed~$7$, $B{=}1000$, $\gamma{=}0.01$).",
        r"Slope CIs are Wald 95\% on the certificate. GBM-isotonic is the locked",
        r"incumbent; GBM-Platt is the one-cycle re-audit (router vs that incumbent).",
        r"NPI rows are exploratory REPLACE of NPI by GBM-Platt.}",
        r"\label{tab:npi_recal}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Incumbent & Test NLL & Cert $\bar d$ & Cert slope (95\% CI) & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
    ]
    short = {
        "GBM isotonic (locked incumbent)": "GBM isotonic",
        "GBM Platt (one-cycle re-audit)": "GBM Platt",
        "NPI isotonic": "NPI isotonic",
        "NPI Platt": "NPI Platt",
    }
    for row in rows_inc:
        lines.append(
            f"{short[row['name']]} & {row['test_nll']:.3f} & ${row['mean_d']:+.3f}$ & "
            f"{row['slope']:.2f} $[{fmt_ci(row['slope_lo'], row['slope_hi'])}]$ & "
            f"{row['U']:+.3f} & {act_tex(row)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\vspace{0.4em}",
        r"{\footnotesize Router vs GBM-Platt is the same-certificate re-audit after one",
        r"Platt cycle. Keep means $U{\not<}{-}\gamma$.}",
        r"\end{table}",
        r"",
    ]
    (PAPER / "npi_recal.tex").write_text("\n".join(lines))

    pn, pg = payload["perf_npi_platt"], payload["perf_gbm_platt"]
    (PAPER / "basic_perf.tex").write_text(
        "\n".join(
            [
                r"\begin{table}[t]",
                r"\centering",
                r"\small",
                r"\caption{Locked METABRIC test performance (no-\texttt{COHORT}) for the",
                r"exploratory clinical incumbent (Platt-NPI) and Platt-GBM.",
                r"NLL is the primary proper scoring rule; AUROC/Brier are descriptive.",
                r"Calibration intercept/slope from logistic recalibration of logit-scores",
                r"(ideal $(0,1)$); ECE is equal-width 10-bin expected calibration error.}",
                r"\label{tab:basic_perf}",
                r"\resizebox{\linewidth}{!}{%",
                r"\begin{tabular}{lrrrrrr}",
                r"\toprule",
                r"Model & NLL $\downarrow$ & Brier $\downarrow$ & AUROC $\uparrow$ & Intercept & Slope & ECE $\downarrow$ \\",
                r"\midrule",
                f"Platt-NPI & {pn['nll']:.3f} & {pn['brier']:.3f} & {pn['auroc']:.3f} & "
                f"${pn['intercept']:+.3f}$ & ${pn['slope']:.3f}$ & ${pn['ece']:.3f}$ \\\\",
                f"Platt-GBM & {pg['nll']:.3f} & {pg['brier']:.3f} & {pg['auroc']:.3f} & "
                f"${pg['intercept']:+.3f}$ & ${pg['slope']:.3f}$ & ${pg['ece']:.3f}$ \\\\",
                r"\bottomrule",
                r"\end{tabular}}",
                r"\end{table}",
                r"",
            ]
        )
    )

    elines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{No-\texttt{COHORT} $\varepsilon$-clipping sensitivity of the",
        r"\emph{router} NLL gate vs isotonic GBM ($\gamma{=}0.01$). Primary protocol",
        r"uses $\varepsilon{=}10^{-6}$.}",
        r"\label{tab:eps_gate_sens}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"$\varepsilon$ & mean $d$ & $\max|d|$ & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
    ]
    for row in clip_rows:
        elines.append(
            f"{row['eps']:.0e} & {row['mean_d']:+.3f} & {row['max_abs']:.1f} & "
            f"{row['U']:+.3f} & {row['action']} \\\\"
        )
    elines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r""]
    (PAPER / "eps_gate_sens.tex").write_text("\n".join(elines))

    slines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{No-\texttt{COHORT} soft-ensemble certificate gates vs isotonic GBM",
        r"at heavier clipping. Pass requires $U{<}{-}\gamma$.}",
        r"\label{tab:soft_eps_sens}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"$\varepsilon$ & Challenger & $\bar d$ & $U$ & Gate \\",
        r"\midrule",
    ]
    lab = {
        "stacking": "Stacking",
        "weighted_ensemble": "Weighted ensemble",
        "moe_gate": "MoE gate",
    }
    for row in soft_eps:
        slines.append(
            f"{row['eps']} & {lab[row['name']]} & ${row['mean_d']:+.3f}$ & "
            f"${row['U']:+.3f}$ & {'pass' if row['pass'] else 'fail'} \\\\"
        )
    slines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r""]
    (PAPER / "soft_eps_sens.tex").write_text("\n".join(slines))

    print(json.dumps({k: payload[k] for k in ("n_features", "sigma_gbmplatt_minus_npiplatt_cert", "n_plan", "replace_npiplatt_gbmplatt")}, indent=2))
    print("clip", clip_rows)
    print("soft_eps", soft_eps)
    print("incumbents")
    for row in rows_inc:
        print(row["name"], row["test_nll"], row["U"], row["action"])
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
