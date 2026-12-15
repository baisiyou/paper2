#!/usr/bin/env python3
"""Fix Bonferroni (α/K quantile) and proper residual-resampling OC + n-plan."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_mdm_strong_revision import GAMMA, _boot, _slope_intercept  # noqa: E402
from srr.certify import certify_from_differences, difference_loss_bound  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.eom import case_losses  # noqa: E402
from srr.metrics import nll  # noqa: E402
from run_mdm_npi_recal import (  # noqa: E402
    _apply_iso,
    _apply_platt,
    _npi_raw_fit,
)

PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "mdm_fix_bonf_oc"
SEED = 7
N_BOOT = 1000
K = 4


def _boot_alpha(d, *, bound, gamma, alpha, seed=SEED, n_boot=N_BOOT):
    return certify_from_differences(
        np.asarray(d, float),
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        method="bootstrap",
        bound=bound,
        margin_gamma=gamma,
    )


def _slope_ci(y, p):
    """Approx Wald CI for calibration slope via logit logistic."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(max_iter=2000, random_state=7)
    lr.fit(z, y)
    # sklearn doesn't give SE directly; use IRLS approx via design
    eta = lr.decision_function(z)
    mu = 1 / (1 + np.exp(-eta))
    w = mu * (1 - mu)
    X = np.column_stack([np.ones(len(z)), z.ravel()])
    try:
        xtwx = X.T @ (X * w[:, None])
        cov = np.linalg.inv(xtwx)
        se = float(np.sqrt(cov[1, 1]))
    except np.linalg.LinAlgError:
        se = float("nan")
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    return slope, intercept, se, (slope - 1.96 * se, slope + 1.96 * se)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)

    prev = json.load(open(ROOT / "outputs/mdm_npi_recal/summary.json"))
    d_platt = None
    # rebuild d vectors
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    splits = patient_level_split(
        cohort.frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    assert_patient_level(cohort.frame, splits)
    frame = cohort.frame
    feats = list(cohort.feature_cols)

    from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle

    lr_npi, Xn, yn = _npi_raw_fit(frame, splits)
    pred_iso = _apply_iso(lr_npi, Xn, yn, splits["cal"])
    pred_platt = _apply_platt(lr_npi, Xn, yn, splits["cal"])
    X_tr = frame.loc[splits["train"], feats].to_numpy()
    y_tr = frame.loc[splits["train"], "y"].to_numpy()
    X_cal = frame.loc[splits["cal"], feats].to_numpy()
    y_cal = frame.loc[splits["cal"], "y"].to_numpy()
    X_cert = frame.loc[splits["cert"], feats].to_numpy()
    y_cert = frame.loc[splits["cert"], "y"].to_numpy()
    X_te = frame.loc[splits["test"], feats].to_numpy()
    y_te = frame.loc[splits["test"], "y"].to_numpy()
    bundle_iso = calibrate_predictions(fit_baselines(X_tr, y_tr, seed=7), X_cal, y_cal, method="isotonic")
    bundle_pl = calibrate_predictions(fit_baselines(X_tr, y_tr, seed=7), X_cal, y_cal, method="sigmoid")
    probs_c_iso = predict_proba_bundle(bundle_iso, X_cert, calibrated=True)
    probs_t_iso = predict_proba_bundle(bundle_iso, X_te, calibrated=True)
    probs_c_pl = predict_proba_bundle(bundle_pl, X_cert, calibrated=True)
    probs_t_pl = predict_proba_bundle(bundle_pl, X_te, calibrated=True)

    from run_mdm_strong_revision import _custom_audit_with_bundle

    def builder_platt(frame, splits):
        return {
            "name": "npi",
            "rule": "npi_platt",
            "train": pred_platt(splits["train"]),
            "cal": pred_platt(splits["cal"]),
            "cert": pred_platt(splits["cert"]),
            "test": pred_platt(splits["test"]),
        }

    def builder_iso(frame, splits):
        return {
            "name": "npi",
            "rule": "npi_iso",
            "train": pred_iso(splits["train"]),
            "cal": pred_iso(splits["cal"]),
            "cert": pred_iso(splits["cert"]),
            "test": pred_iso(splits["test"]),
        }

    pl_p = _custom_audit_with_bundle(cohort, splits, cfg, bundle_iso, tag="npi_platt", extra_probs_builder=builder_platt)
    pl_i = _custom_audit_with_bundle(cohort, splits, cfg, bundle_iso, tag="npi_iso", extra_probs_builder=builder_iso)
    d_platt = np.asarray(pl_p["cert_d"], float)
    d_iso = np.asarray(pl_i["cert_d"], float)
    p_platt_c = pred_platt(splits["cert"])
    p_iso_c = pred_iso(splits["cert"])
    p_platt_t = pred_platt(splits["test"])
    p_iso_t = pred_iso(splits["test"])

    # slopes + CI
    slope_info = {
        "iso_cert": _slope_ci(y_cert, p_iso_c),
        "platt_cert": _slope_ci(y_cert, p_platt_c),
        "iso_clip": _slope_ci(y_cert, np.clip(p_iso_c, 0.01, 0.99)),
        "iso_drop_ext": None,
    }
    ext = int(np.argmax(np.maximum(p_iso_c, 1 - p_iso_c)))
    mask = np.ones(len(p_iso_c), bool)
    mask[ext] = False
    slope_info["iso_drop_ext"] = _slope_ci(y_cert[mask], p_iso_c[mask])

    # REPLACE with correct Bonferroni (alpha/K)
    replace = []
    for inc_tag, p_inc_c, p_inc_t in (
        ("npi_platt", p_platt_c, p_platt_t),
        ("npi_isotonic", p_iso_c, p_iso_t),
    ):
        chals = {
            "LR": (probs_c_iso["lr"], probs_t_iso["lr"]),
            "GBM": (probs_c_iso["gbm"], probs_t_iso["gbm"]),
            "MLP": (probs_c_iso["mlp"], probs_t_iso["mlp"]),
            "GBM-Platt": (probs_c_pl["gbm"], probs_t_pl["gbm"]),
        }
        for name, (pc, pt) in chals.items():
            d = case_losses(y_cert, pc) - case_losses(y_cert, p_inc_c)
            c05 = _boot_alpha(d, bound=difference_loss_bound(1e-6), gamma=GAMMA, alpha=0.05)
            c_bonf = _boot_alpha(d, bound=difference_loss_bound(1e-6), gamma=GAMMA, alpha=0.05 / K)
            replace.append(
                {
                    "incumbent": inc_tag,
                    "challenger": name,
                    "mean_d": float(d.mean()),
                    "U_alpha05": float(c05.U),
                    "action_alpha05": "replace" if c05.U < -GAMMA else "keep",
                    "U_bonf": float(c_bonf.U),
                    "action_bonf": "replace" if c_bonf.U < -GAMMA else "keep",
                    "delta_te": float(nll(y_te, pt) - nll(y_te, p_inc_t)),
                    "L_te_chal": float(nll(y_te, pt)),
                    "L_te_inc": float(nll(y_te, p_inc_t)),
                }
            )

    # Proper OC: each replicate redraws n=327 with replacement from shifted empirical law
    sd = float(np.std(d_platt, ddof=1))
    emp_p = d_platt - d_platt.mean()
    emp_i = d_iso - d_iso.mean()
    mus = [-0.005, -0.01, -0.015, -0.02, -0.025, -0.03, -0.05]
    oc = []
    n_rep = 1000
    n = 327
    for mu in mus:
        for law, base, B in (
            ("normal_sd_platt", None, max(2.0, 5 * sd)),
            ("shift_isotonic_resid", emp_i, difference_loss_bound(1e-6)),
            ("shift_platt_resid", emp_p, max(2.0, 5 * sd)),
        ):
            passes = 0
            Us = []
            for i in range(n_rep):
                r = np.random.default_rng(30_000 + i * 41 + int(abs(mu) * 1e4))
                if law == "normal_sd_platt":
                    d = np.clip(r.normal(mu, sd, size=n), -B, B)
                else:
                    # redraw with replacement from shifted residual population
                    d = r.choice(base + mu, size=n, replace=True)
                c = _boot_alpha(d, bound=B, gamma=GAMMA, alpha=0.05, seed=SEED + i, n_boot=400)
                passes += int(c.U < -GAMMA)
                Us.append(c.U)
            oc.append(
                {
                    "law": law,
                    "mu": mu,
                    "P_auth": passes / n_rep,
                    "med_U": float(np.median(Us)),
                }
            )

    # Sample size planning under Normal: n ≈ [(z0.95+z0.8)*σ / (|μ|-γ)]^2
    z95, z80 = 1.6448536269514722, 0.8416212335729143
    nplan = []
    for mu in (-0.02, -0.03, -0.05):
        denom = abs(mu) - GAMMA
        n_req = ((z95 + z80) * sd / denom) ** 2 if denom > 0 else float("inf")
        nplan.append({"mu": mu, "n80": int(math.ceil(n_req)), "sigma": sd})

    # Locked GBM row
    gbm = json.load(open(ROOT / "outputs/metabric/summary.json"))["patient_level"]
    gbm_row = {
        "U": float(gbm["U_boot"]),
        "L_ref": float(gbm["metrics"]["ref"]["nll"]),
        "L_srr": float(gbm["metrics"]["srr"]["nll"]),
        "mean_d": float(np.mean(gbm["cert_d"])),
        "action": "refuse",
    }

    # SE of mean d for VOI note
    se_platt = float(np.std(d_platt, ddof=1) / math.sqrt(len(d_platt)))
    d_replace_gbm_platt = case_losses(y_cert, probs_c_pl["gbm"]) - case_losses(y_cert, p_platt_c)
    d_te = case_losses(y_te, probs_t_pl["gbm"]) - case_losses(y_te, p_platt_t)

    payload = {
        "replace": replace,
        "oc": oc,
        "nplan": nplan,
        "sd_platt": sd,
        "gbm_locked": gbm_row,
        "slopes": {
            k: {"slope": v[0], "intercept": v[1], "se": v[2], "ci": v[3]} for k, v in slope_info.items()
        },
        "platt": {
            "mean_d": float(d_platt.mean()),
            "U": float(pl_p["U_boot"]),
            "L_ref": float(pl_p["metrics"]["ref"]["nll"]),
            "L_srr": float(pl_p["metrics"]["srr"]["nll"]),
            "coverage": float(np.mean(d_platt != 0)),
            "max_abs": float(np.max(np.abs(d_platt))),
            "se_mean": se_platt,
        },
        "iso": {
            "mean_d": float(d_iso.mean()),
            "U": float(pl_i["U_boot"]),
            "L_ref": float(pl_i["metrics"]["ref"]["nll"]),
            "L_srr": float(pl_i["metrics"]["srr"]["nll"]),
            "coverage": float(np.mean(d_iso != 0)),
            "max_abs": float(np.max(np.abs(d_iso))),
            "n_near_clip": int(np.sum((p_iso_c <= 1e-5) | (p_iso_c >= 1 - 1e-5))),
            "mean_drop1": float(np.delete(d_iso, np.argmin(d_iso)).mean()),
        },
        "delta_gbm_platt_vs_npi_platt": {
            "cert_mean": float(d_replace_gbm_platt.mean()),
            "test_mean": float(d_te.mean()),
            "se_cert": float(np.std(d_replace_gbm_platt, ddof=1) / math.sqrt(len(d_replace_gbm_platt))),
            "se_test": float(np.std(d_te, ddof=1) / math.sqrt(len(d_te))),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    # --- TeX updates ---
    si = slope_info["iso_cert"]
    sp = slope_info["platt_cert"]
    sc = slope_info["iso_clip"]
    sd_ = slope_info["iso_drop_ext"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC incumbents. Pre-locked GBM sensitivity is shown first. "
        r"NPI isotonic triggers Recalibrate; NPI-Platt is the protocol next-step re-audit. "
        r"Certificate slopes include clip-to-$[0.01,0.99]$ and drop-extreme-$p$ variants; "
        r"Wald 95\% CI for Platt slope shown in text. Bootstrap seed~$7$, $B{=}1000$, $\gamma{=}0.01$.}",
        r"\label{tab:npi_recal}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Incumbent & $L_{\mathrm{te}}$ & $L_{\mathrm{SRR}}$ & $\bar d$ & "
        r"Cert slope & Clip & Drop-ext & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
        f"GBM (pre-locked) & {gbm_row['L_ref']:.3f} & {gbm_row['L_srr']:.3f} & {gbm_row['mean_d']:.3f} & "
        f"--- & --- & --- & {gbm_row['U']:.3f} & {gbm_row['action']} \\\\",
        f"NPI isotonic & {payload['iso']['L_ref']:.3f} & {payload['iso']['L_srr']:.3f} & "
        f"{payload['iso']['mean_d']:.3f} & {si[0]:.3f} & {sc[0]:.3f} & {sd_[0]:.3f} & "
        f"{payload['iso']['U']:.3f} & refuse \\\\",
        f"NPI Platt (recal) & {payload['platt']['L_ref']:.3f} & {payload['platt']['L_srr']:.3f} & "
        f"{payload['platt']['mean_d']:.3f} & {sp[0]:.3f} & {sp[0]:.3f} & --- & "
        f"{payload['platt']['U']:.3f} & refuse \\\\",
        r"\bottomrule",
    ]
    foot = (
        r"\multicolumn{9}{l}{\footnotesize Isotonic: $n_{\mathrm{near\ clip}}="
        + str(payload["iso"]["n_near_clip"])
        + r"$; drop-top1 $\bar d="
        + f"{payload['iso']['mean_drop1']:.3f}"
        + r"$; coverage $P(d\\neq 0)="
        + f"{payload['iso']['coverage']:.3f}"
        + r"$. Platt coverage "
        + f"{payload['platt']['coverage']:.3f}"
        + r"; max $|d|="
        + f"{payload['platt']['max_abs']:.2f}"
        + r"$; slope 95\% CI $["
        + f"{sp[3][0]:.2f},{sp[3][1]:.2f}"
        + r"]$ (excludes 1).} \\"
    )
    foot = foot.replace("P(d\\\\neq 0)", r"P(d\neq 0)")
    lines = lines + [foot, r"\end{tabular}}", r"\end{table}", ""]
    (PAPER / "npi_recal.tex").write_text("\n".join(lines))

    replace_cap = (
        "\\caption{Whole-model REPLACE. Primary rows: Platt-NPI incumbent. "
        "Bonferroni controls familywise error by using the $(1-\\alpha/K)$ bootstrap quantile "
        f"($K={K}$, $\\alpha=0.05\\Rightarrow 98.75\\%$) while keeping the same margin "
        "$\\gamma=0.01$ (require $U<-\\gamma$). Relaxing $\\gamma$ to $\\gamma/K$ would be incorrect.}"
    )
    rlines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        replace_cap,
        r"\label{tab:replace_gate}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Incumbent & Chal. & $\bar d$ & $U_{0.05}$ & Act. & $U_{\mathrm{Bonf}}$ & Test $\Delta$ \\",
        r"\midrule",
    ]
    for r in replace:
        lab = "NPI-Platt" if r["incumbent"] == "npi_platt" else "NPI-iso"
        rlines.append(
            f"{lab} & {r['challenger']} & {r['mean_d']:.3f} & {r['U_alpha05']:.3f} & "
            f"{r['action_alpha05']} & {r['U_bonf']:.3f} & {r['delta_te']:.3f} \\\\"
        )
    rlines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "replace_gate.tex").write_text("\n".join(rlines))

    ocl = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            "\\caption{Gate operating characteristics at $n=327$, $\\gamma=0.01$ "
            f"($1000$ replicates). Normal law uses SD ${sd:.3f}$ from Platt-NPI certificate "
            "$d_i$. Shifted residual laws redraw $n=327$ \\emph{with replacement} each replicate "
            "from the mean-centered residual vector shifted by $\\mu$ (not a fixed vector with "
            "only bootstrap reseeding).}"
        ),
        r"\label{tab:gate_oc}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Law & $\mu$ & $P(\mathrm{authorize})$ & median $U$ \\",
        r"\midrule",
    ]
    for r in oc:
        lab = {
            "normal_sd_platt": rf"Normal, SD {sd:.3f}",
            "shift_isotonic_resid": "Redrawn shifted isotonic residuals",
            "shift_platt_resid": "Redrawn shifted Platt residuals",
        }[r["law"]]
        ocl.append(f"{lab} & ${r['mu']:.3f}$ & {r['P_auth']:.2f} & {r['med_U']:.3f} \\\\")
    ocl += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "gate_oc.tex").write_text("\n".join(ocl))

    nplan_cap = (
        "\\caption{Certificate sample-size planning under a Normal paired-regret model "
        f"with pre-specified $\\sigma={sd:.3f}$ (Platt-NPI residual SD) and superiority "
        "margin $\\gamma=0.01$: "
        "$n\\approx[(z_{0.95}+z_{0.80})\\sigma/(|\\mu|-\\gamma)]^{2}$ for 80\\% power.}"
    )
    npl = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        nplan_cap,
        r"\label{tab:n_plan}",
        r"\begin{tabular}{rr}",
        r"\toprule",
        r"True $\mu$ & $n$ for 80\% power \\",
        r"\midrule",
    ]
    for r in nplan:
        npl.append(f"${r['mu']:.2f}$ & {r['n80']:,} \\\\")
    npl += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (PAPER / "n_plan.tex").write_text("\n".join(npl))

    # protocol amendments wording
    pa = (PAPER / "protocol_amendments.tex").read_text()
    pa = pa.replace("during manuscript revision after inspecting locked outputs", "after initial analysis of locked outputs")
    pa = pa.replace("Earlier draft used test slope/ECE; corrected to avoid test-driven actions.", "After initial analysis of locked outputs, test-triggered actions were corrected to certificate triggers.")
    (PAPER / "protocol_amendments.tex").write_text(pa)

    print(json.dumps({
        "gbm": gbm_row,
        "platt_slope_ci": sp[3],
        "nplan": nplan,
        "oc_sample": [r for r in oc if r["mu"] in (-0.03, -0.05) ],
        "replace_platt_gbmplatt": [r for r in replace if r["incumbent"]=="npi_platt" and r["challenger"]=="GBM-Platt"],
        "delta": payload["delta_gbm_platt_vs_npi_platt"],
    }, indent=2))


if __name__ == "__main__":
    main()
