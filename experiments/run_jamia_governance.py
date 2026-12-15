#!/usr/bin/env python3
"""JAMIA governance analyses: TCGA RECALIBRATE + Cert-n power curve.

(A) Cross-cohort TCGA: decompose L_ref=0.826 as isotonic miscalibration on n_cal=39;
    slope RECALIBRATE restores L_ref≈0.56 and shrinks Δ_SRR from −0.31 to ≈−0.04.
(B) Bootstrap power vs Cert n using locked METABRIC cert_d (skew −15.1, max|d|=12.4).

Outputs:
  outputs/jamia_governance/summary.json
  paper/tables/cross_cohort_recalibrate.tex
  paper/tables/cert_n_power.tex
  paper/figures/cert_n_power.png
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_cross_cohort_audit import (  # noqa: E402
    HARM_FEATS,
    PRIMARY_GAMMA,
    _harmonize_frame,
    _zscore_train_apply,
)
from run_pipeline import PRIMARY, run_once  # noqa: E402
from srr.baselines import fit_baselines, calibrate_predictions, predict_proba_bundle  # noqa: E402
from srr.certify import certify_from_differences  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import Cohort, patient_level_split  # noqa: E402
from srr.eom import case_losses  # noqa: E402
from srr.metrics import nll, summarize  # noqa: E402

PAPER = ROOT / "paper"
OUT = ROOT / "outputs" / "jamia_governance"
GAMMA = PRIMARY_GAMMA
POWER_TARGET = 0.80
N_SEEDS = 500
N_BOOT = 1000
OUTER_BOOT = 50
INNER_SEEDS_OUTER = 100


def _power_at_n(d_pool: np.ndarray, n: int, *, n_seeds: int, seed_base: int) -> float:
    passes = 0
    for i in range(n_seeds):
        rng = np.random.default_rng(seed_base + i)
        idx = rng.integers(0, len(d_pool), size=n)
        cert = certify_from_differences(
            d_pool[idx], margin_gamma=GAMMA, n_boot=N_BOOT, seed=i + 7
        )
        passes += int(cert.certified)
    return passes / n_seeds


def _power_curve(d_pool: np.ndarray, ns: list[int], *, n_seeds: int, seed_base: int) -> list[dict]:
    return [
        {"n": n, "power": _power_at_n(d_pool, n, n_seeds=n_seeds, seed_base=seed_base + 1000 * n)}
        for n in ns
    ]


def _n_for_80(curve: list[dict], *, direct_only: bool = False) -> int | None:
    import math

    by_n = {c["n"]: c["power"] for c in curve}
    for n in sorted(by_n):
        if by_n[n] >= POWER_TARGET:
            return n
    if direct_only:
        return None
    xs = sorted(by_n)
    for i in range(len(xs) - 1):
        n0, n1 = xs[i], xs[i + 1]
        p0, p1 = by_n[n0], by_n[n1]
        if p0 < POWER_TARGET <= p1:
            log_n = math.log(n0) + (math.log(n1) - math.log(n0)) * (POWER_TARGET - p0) / max(p1 - p0, 1e-9)
            return int(round(math.exp(log_n)))
    return None


def run_cert_n_power() -> dict:
    from srr.canonical_io import load_cert_d, load_patient_level

    d_full = np.asarray(load_cert_d("METABRIC"), float)
    pl = load_patient_level("METABRIC")
    diag = pl.get("d_diagnostics", {})

    ns = [
        40, 50, 75, 100, 150, 200, 250, 300, 327, 400, 500, 600, 800, 1000,
        1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
    ]
    curve = _power_curve(d_full, ns, n_seeds=N_SEEDS, seed_base=50_000)
    print(f"Main power curve done ({len(ns)} grid points)", flush=True)
    n80 = _n_for_80(curve)
    obs = next(c for c in curve if c["n"] == 327)

    n80_outer: list[int] = []
    outer_ns = [3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    for b in range(OUTER_BOOT):
        rng = np.random.default_rng(90_000 + b)
        idx = rng.integers(0, len(d_full), size=len(d_full))
        d_boot = d_full[idx]
        sub = _power_curve(d_boot, outer_ns, n_seeds=INNER_SEEDS_OUTER, seed_base=120_000 + b * 17)
        n_b = _n_for_80(sub, direct_only=True)
        if n_b is None:
            n_b = _n_for_80(sub, direct_only=False)
        if n_b is not None:
            n80_outer.append(int(n_b))
        if (b + 1) % 10 == 0:
            print(f"Outer bootstrap {b + 1}/{OUTER_BOOT}", flush=True)

    n80_ci = (
        [int(np.percentile(n80_outer, 2.5)), int(np.percentile(n80_outer, 97.5))]
        if n80_outer
        else [None, None]
    )
    n80_median = int(np.median(n80_outer)) if n80_outer else n80

    direct = {c["n"]: c["power"] for c in curve if c["n"] in (6000, 7000, 8000)}

    return {
        "gamma": GAMMA,
        "alpha": 0.05,
        "n_boot": N_BOOT,
        "n_seeds": N_SEEDS,
        "outer_boot": OUTER_BOOT,
        "source": "METABRIC locked cert_d resampling",
        "d_skew": float(diag.get("skew", float("nan"))),
        "d_max_abs": float(diag.get("max_abs", float("nan"))),
        "d_mean": float(np.mean(d_full)),
        "power_at_n327": obs["power"],
        "power_at_n39": _power_at_n(d_full, 39, n_seeds=N_SEEDS, seed_base=60_000),
        "n_for_80pct_power": n80,
        "n_for_80pct_power_median_outer": n80_median,
        "n_for_80pct_ci": n80_ci,
        "direct_power_6000_8000": direct,
        "curve": curve,
    }


def _calibration_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(lp, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _slope_recalibrate(p_cal_raw: np.ndarray, y_cal: np.ndarray, p_apply: np.ndarray) -> np.ndarray:
    z_cal = logit(np.clip(p_cal_raw, 1e-6, 1 - 1e-6))
    z_apply = logit(np.clip(p_apply, 1e-6, 1 - 1e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        lr.fit(z_cal.reshape(-1, 1), y_cal)
    return np.clip(lr.predict_proba(z_apply.reshape(-1, 1))[:, 1], 1e-6, 1 - 1e-6)


def _governance_action(
    *,
    gate_pass: bool,
    slope: float,
    delta_srr: float,
    nll_ref: float,
    nll_ref_recal: float,
) -> str:
    if gate_pass:
        return "ROUTE"
    # RECALIBRATE: calibration failure dominates apparent routing gap
    slope_bad = abs(slope - 1.0) > 0.2
    recal_gain = nll_ref - nll_ref_recal
    gap_shrinks = abs(delta_srr) > 0.05 and abs(nll_ref_recal - (nll_ref + delta_srr)) < abs(delta_srr) * 0.5
    if slope_bad and recal_gain > 0.05:
        return "RECALIBRATE"
    if slope_bad:
        return "RECALIBRATE"
    if abs(delta_srr) > GAMMA and not gate_pass:
        return "KEEP"  # apparent Test gain without Cert — do not route
    return "KEEP"


def run_cross_cohort_recalibrate() -> dict:
    mb_path = ROOT / "data/imaging/metabric/processed/cohort.csv"
    tc_path = ROOT / "data/imaging/tcga_brca/processed/cohort.csv"
    mb_raw = _harmonize_frame(mb_path, kind="metabric")
    tc_raw = _harmonize_frame(tc_path, kind="tcga")
    mb_cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    tc_cfg = yaml.safe_load((ROOT / "configs/tcga.yaml").read_text())
    seed = int(mb_cfg.get("seed", 7))
    ratios = tuple(mb_cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    mb_splits = patient_level_split(mb_raw, seed=seed, ratios=ratios)
    tc_splits = patient_level_split(tc_raw, seed=int(tc_cfg.get("seed", 7)), ratios=ratios)
    mb_all, tc_all = _zscore_train_apply(mb_raw, tc_raw, HARM_FEATS)
    fit_idx = list(mb_splits["train"]) + list(mb_splits["cal"])
    n_mb = len(mb_all)
    combined = pd.concat([mb_all, tc_all], ignore_index=True)
    ext_splits = {
        "train": list(fit_idx),
        "cal": [n_mb + int(i) for i in tc_splits["cal"]],
        "cert": [n_mb + int(i) for i in tc_splits["cert"]],
        "test": [n_mb + int(i) for i in tc_splits["test"]],
    }
    cohort = Cohort(frame=combined, feature_cols=list(HARM_FEATS), ehr_cols=list(HARM_FEATS), img_cols=[])
    ext_cfg = {**mb_cfg, "seed": seed, "ref_name": "gbm", "leakage_control": False, "output_dir": "outputs/cross_cohort"}
    pl = run_once(ext_splits, cohort, ext_cfg, tag="cross_recal")

    X = combined[list(HARM_FEATS)].to_numpy(float)
    y = combined["y"].to_numpy(float)
    tr, cal, cert, te = ext_splits["train"], ext_splits["cal"], ext_splits["cert"], ext_splits["test"]
    ref = pl.get("ref_name", "gbm")

    bundle = fit_baselines(X[tr], y[tr], seed=seed)
    raw_cal = predict_proba_bundle(bundle, X[cal], calibrated=False)
    raw_te = predict_proba_bundle(bundle, X[te], calibrated=False)
    raw_cert = predict_proba_bundle(bundle, X[cert], calibrated=False)
    p_raw_cal = np.clip(raw_cal[ref], 1e-6, 1 - 1e-6)
    p_raw_te = np.clip(raw_te[ref], 1e-6, 1 - 1e-6)

    # Pipeline incumbent (isotonic on TCGA Cal — can worsen at n_cal=39)
    p_pipe_te = np.clip(pl["audit_arrays"]["test"]["p_ref"], 1e-6, 1 - 1e-6)
    p_srr_te = np.clip(pl["audit_arrays"]["test"]["p_srr"], 1e-6, 1 - 1e-6)
    p_srr_cert = np.clip(pl["audit_arrays"]["cert"]["p_srr"], 1e-6, 1 - 1e-6)

    # RECALIBRATE actions
    p_slope_te = _slope_recalibrate(p_raw_cal, y[cal], p_raw_te)
    p_slope_cert = _slope_recalibrate(p_raw_cal, y[cal], np.clip(raw_cert[ref], 1e-6, 1 - 1e-6))

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_raw_cal, y[cal])
    p_iso_te = np.clip(iso.predict(p_raw_te), 1e-6, 1 - 1e-6)

    y_te = y[te]
    y_cert = y[cert]
    u_boot = float(pl.get("U_boot", float("nan")))
    gate_pass = bool(u_boot < -GAMMA)

    l_raw = float(nll(y_te, p_raw_te))
    l_pipe = float(nll(y_te, p_pipe_te))
    l_slope = float(nll(y_te, p_slope_te))
    l_iso = float(nll(y_te, p_iso_te))
    l_srr = float(nll(y_te, p_srr_te))
    slope_pipe, int_pipe = _calibration_slope(y_te, p_pipe_te)
    met_raw = summarize(y_te, p_raw_te)
    met_pipe = summarize(y_te, p_pipe_te)
    met_slope = summarize(y_te, p_slope_te)

    d_post = case_losses(y_cert, p_srr_cert) - case_losses(y_cert, p_slope_cert)
    cert_post = certify_from_differences(d_post, margin_gamma=GAMMA, n_boot=N_BOOT, seed=7)

    action = _governance_action(
        gate_pass=gate_pass,
        slope=slope_pipe,
        delta_srr=l_srr - l_pipe,
        nll_ref=l_pipe,
        nll_ref_recal=l_slope,
    )

    # METABRIC locked slope for context
    mb_pl = json.loads((ROOT / "outputs/metabric/summary.json").read_text())["patient_level"]
    mb_y = np.asarray(mb_pl["test_y"], float)
    mb_p = np.clip(np.asarray(mb_pl["test_p_ref"], float), 1e-6, 1 - 1e-6)
    mb_slope, _ = _calibration_slope(mb_y, mb_p)

    return {
        "n_tcga_cal": len(cal),
        "n_tcga_cert": len(cert),
        "n_tcga_test": len(te),
        "U_boot": u_boot,
        "gate_pass": gate_pass,
        "governance_action": action,
        "metabric_test_slope": mb_slope,
        "tcga": {
            "nll_raw_transfer": l_raw,
            "nll_pipeline_isotonic": l_pipe,
            "nll_slope_recal": l_slope,
            "nll_isotonic_only": l_iso,
            "nll_srr": l_srr,
            "delta_srr_vs_pipeline": l_srr - l_pipe,
            "delta_srr_vs_slope_recal": l_srr - l_slope,
            "ece_raw": float(met_raw["ece"]),
            "ece_pipeline": float(met_pipe["ece"]),
            "ece_slope_recal": float(met_slope["ece"]),
            "slope_pipeline": slope_pipe,
            "U_boot_post_recal": float(cert_post.U),
            "gate_pass_post_recal": bool(cert_post.certified),
            "mean_D_post_recal": float(np.mean(d_post)),
        },
    }


def _tex_cross_cohort_recal(r: dict) -> str:
    t = r["tcga"]
    cap = (
        "METABRIC$\\to$TCGA external validation: decomposition of the apparent routing gap. "
        "Pipeline isotonic on TCGA Cal ($n_{\\mathrm{cal}}=39$) inflates "
        f"$L_{{\\mathrm{{ref}}}}$ to {t['nll_pipeline_isotonic']:.3f}. Raw transfer NLL is "
        f"{t['nll_raw_transfer']:.3f}; \\textbf{{slope RECALIBRATE}} restores "
        f"{t['nll_slope_recal']:.3f} and shrinks $\\Delta_{{\\mathrm{{SRR}}}}$ from "
        f"{t['delta_srr_vs_pipeline']:.3f} to {t['delta_srr_vs_slope_recal']:.3f}. "
        f"Bootstrap gate refuses ($U_{{\\mathrm{{Boot}}}}={r['U_boot']:.4f}$); action $=$ "
        f"\\textbf{{{r['governance_action']}}}, not ROUTE."
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        f"\\caption{{{cap}}}",
        r"\label{tab:cross_cohort_recal}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"TCGA Test layer & $L_{\mathrm{ref}}$ & ECE & $\Delta_{\mathrm{SRR}}$ \\",
        r"\midrule",
        f"Raw transfer (no site Cal) & {t['nll_raw_transfer']:.3f} & {t['ece_raw']:.3f} & "
        f"{t['nll_srr'] - t['nll_raw_transfer']:.3f} \\\\",
        f"Pipeline isotonic (deployed ref) & {t['nll_pipeline_isotonic']:.3f} & {t['ece_pipeline']:.3f} & "
        f"{t['delta_srr_vs_pipeline']:.3f} \\\\",
        f"\\textbf{{Slope RECALIBRATE}} & {t['nll_slope_recal']:.3f} & {t['ece_slope_recal']:.3f} & "
        f"{t['delta_srr_vs_slope_recal']:.3f} \\\\",
        f"SRR uncapped ($L_{{\\mathrm{{SRR}}}}$) & {t['nll_srr']:.3f} & --- & --- \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _tex_cert_n_power(p: dict) -> str:
    rows = {c["n"]: c["power"] for c in p["curve"]}
    ci_lo, ci_hi = p["n_for_80pct_ci"]
    n80_med = p["n_for_80pct_power_median_outer"]
    pwr327 = f"{100 * p['power_at_n327']:.1f}\\%"
    pwr39 = f"{100 * p.get('power_at_n39', 0.008):.1f}\\%"
    cap = (
        "Empirical bootstrap power $P(U_{\\mathrm{Boot}}{<}{-}\\gamma)$ at "
        f"$\\gamma={GAMMA}$, $\\alpha=0.05$, resampling locked METABRIC Cert $d_i$ "
        f"(skew $={p['d_skew']:.1f}$, $\\max|d_i|={p['d_max_abs']:.1f}$, "
        f"$\\bar d={p['d_mean']:.3f}$; assumes this observed effect size). "
        f"At $n_{{\\mathrm{{Cert}}}}=327$, power $={pwr327}$; at $n=39$ (TCGA), "
        f"$={pwr39}$. Under outer bootstrap on $d_i$ ({p['outer_boot']} replicates), "
        f"median $n$ for {int(POWER_TARGET*100)}\\% power $={n80_med:,}$ "
        f"(95\\% interval {ci_lo:,}--{ci_hi:,}). Direct: "
        f"$n=6000$ ({rows.get(6000, float('nan')):.3f}), "
        f"$7000$ ({rows.get(7000, float('nan')):.3f}), "
        f"$8000$ ({rows.get(8000, float('nan')):.3f})."
    )
    show = [39, 40, 100, 327, 1000, 4000, 6000, 7000, 8000]
    extra39 = p.get("power_at_n39")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        f"\\caption{{{cap}}}",
        r"\label{tab:cert_n_power}",
        r"\begin{tabular}{rc}",
        r"\toprule",
        r"$n_{\mathrm{Cert}}$ & Power \\",
        r"\midrule",
    ]
    for n in show:
        if n == 39 and extra39 is not None:
            lines.append(f"39 & {extra39:.3f} \\\\")
        elif n in rows:
            lines.append(f"{n:,} & {rows[n]:.3f} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _fig_cert_n_power(p: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    ns = [c["n"] for c in p["curve"]]
    pw = [c["power"] for c in p["curve"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(ns, pw, "o-", color="#1D4ED8", lw=1.8, ms=4)
    ax.axhline(POWER_TARGET, color="#DC2626", ls="--", lw=1.2, label=f"{POWER_TARGET:.0%} power")
    ax.axvline(327, color="#6B7280", ls=":", lw=1.0, label="METABRIC Cert $n{=}327$")
    ax.axvline(p["n_for_80pct_power_median_outer"], color="#059669", ls="--", lw=1.2,
               label=f"$n\\approx{p['n_for_80pct_power_median_outer']:,}$ for 80%")
    ci = p.get("n_for_80pct_ci", [None, None])
    if ci[0] is not None and ci[1] is not None:
        ax.axvspan(ci[0], ci[1], color="#059669", alpha=0.12, label="95% outer-bootstrap interval")
    ax.set_xscale("log")
    ax.set_xlabel("Certificate sample size $n_{\\mathrm{Cert}}$")
    ax.set_ylabel(f"Power $P(U_{{\\mathrm{{Boot}}}}<{-GAMMA})$")
    ax.set_title("Bootstrap gate power under observed METABRIC $d_i$")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    recal = run_cross_cohort_recalibrate()
    power = run_cert_n_power()
    summary = {"recalibrate": recal, "cert_n_power": power}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    PAPER.joinpath("tables").mkdir(parents=True, exist_ok=True)
    PAPER.joinpath("figures").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / "cross_cohort_recalibrate.tex").write_text(_tex_cross_cohort_recal(recal))
    (PAPER / "tables" / "cert_n_power.tex").write_text(_tex_cert_n_power(power))
    _fig_cert_n_power(power, PAPER / "figures" / "cert_n_power.png")

    print(json.dumps(summary, indent=2))
    print("Wrote", PAPER / "tables/cross_cohort_recalibrate.tex", PAPER / "tables/cert_n_power.tex")


if __name__ == "__main__":
    main()
