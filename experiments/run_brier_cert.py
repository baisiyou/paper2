#!/usr/bin/env python3
"""Brier vs clipped-NLL certification: clinical holdouts + synthetic power.

Clinical: freeze candidate/ref probs from existing summary pipelines by
re-running holdout once per cohort and certifying both losses.
Synthetic power: P(U<-γ) vs μ for Brier (B=1) vs NLL (B≈13.8).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import PRIMARY, run_once  # noqa: E402
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.certify import (  # noqa: E402
    certify_from_differences,
    difference_brier_bound,
    difference_loss_bound,
    hoeffding_radius,
)
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.eom import build_eom_features, case_losses  # noqa: E402
from srr.ensembles import fit_ensembles, predict_ensembles  # noqa: E402
from srr.oof import build_calibrated_oof_features  # noqa: E402
from srr.reference import select_reference  # noqa: E402
from srr.router import apply_router, fit_router  # noqa: E402


def _cert_pair(y, p_cand, p_ref, *, alpha, n_boot, seed, gamma):
    out = {}
    for loss, bound in (
        ("nll", difference_loss_bound(1e-6)),
        ("brier", difference_brier_bound()),
    ):
        d = case_losses(y, p_cand, kind=loss) - case_losses(y, p_ref, kind=loss)
        boot = certify_from_differences(
            d, alpha=alpha, n_boot=n_boot, seed=seed, method="bootstrap", bound=bound, margin_gamma=gamma
        )
        form = certify_from_differences(
            d, alpha=alpha, n_boot=0, seed=seed, method="hoeffding", bound=bound, margin_gamma=gamma
        )
        eb = certify_from_differences(
            d, alpha=alpha, n_boot=0, seed=seed, method="bernstein", bound=bound, margin_gamma=gamma
        )
        out[loss] = {
            "B": bound,
            "n": int(len(d)),
            "mean_D": float(np.mean(d)),
            "max_abs": float(np.max(np.abs(d))),
            "U_boot": boot.U,
            "boot_pass": boot.certified,
            "B_boot": boot.B_cert,
            "U_formal": form.U,
            "formal_pass": form.certified,
            "B_formal": form.B_cert,
            "U_eb": eb.U,
            "eb_pass": eb.certified,
            "hoeffding_radius": hoeffding_radius(len(d), alpha, bound),
        }
    return out


def _clinical_holdout(cfg_path: str, name: str, root: Path, gamma: float):
    from srr.eom import screen_subgroups

    cfg = yaml.safe_load((root / cfg_path).read_text())
    cfg["leakage_control"] = False
    cohort = load_cohort_from_config(cfg, root)
    splits = patient_level_split(
        cohort.frame,
        seed=cfg["seed"],
        ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
    )
    assert_patient_level(cohort.frame, splits)
    frame = cohort.frame
    feats = cohort.feature_cols
    X_tr = frame.loc[splits["train"], feats].to_numpy()
    y_tr = frame.loc[splits["train"], "y"].to_numpy()
    X_cal = frame.loc[splits["cal"], feats].to_numpy()
    y_cal = frame.loc[splits["cal"], "y"].to_numpy()
    X_cert = frame.loc[splits["cert"], feats].to_numpy()
    y_cert = frame.loc[splits["cert"], "y"].to_numpy()
    X_te = frame.loc[splits["test"], feats].to_numpy()
    y_te = frame.loc[splits["test"], "y"].to_numpy()

    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])
    probs_cal = {k: predict_proba_bundle(bundle, X_cal, calibrated=True)[k] for k in PRIMARY}
    ref, _ = select_reference(probs_cal, y_cal, configured=cfg.get("ref_name"))
    probs_tr = {k: predict_proba_bundle(bundle, X_tr, calibrated=True)[k] for k in PRIMARY}
    probs_cert = {k: predict_proba_bundle(bundle, X_cert, calibrated=True)[k] for k in PRIMARY}
    probs_te = {k: predict_proba_bundle(bundle, X_te, calibrated=True)[k] for k in PRIMARY}
    eom_tr = build_eom_features(frame.loc[splits["train"]], probs_tr, ref)
    eom_cal = build_eom_features(frame.loc[splits["cal"]], probs_cal, ref)
    eom_cert = build_eom_features(frame.loc[splits["cert"]], probs_cert, ref)
    eom_te = build_eom_features(frame.loc[splits["test"]], probs_te, ref)
    rcfg = cfg["router"]
    entropy_thr = float(
        np.quantile(eom_cal["u_entropy"].to_numpy(), float(rcfg.get("max_entropy_q", 0.90)))
    )
    pids_tr = frame.loc[splits["train"], "patient_id"].to_numpy()
    probs_oof, eom_oof = build_calibrated_oof_features(
        frame.loc[splits["train"]],
        X_tr,
        y_tr,
        pids_tr,
        bundle,
        ref,
        seed=cfg["seed"],
        n_splits=int(rcfg.get("n_oof_splits", 5)),
    )
    loss_cal = case_losses(y_cal, probs_cal[ref])
    subs = screen_subgroups(
        eom_cal,
        loss_cal,
        alpha=float(cfg.get("subgroup", {}).get("alpha", 1.1)),
        beta=float(cfg.get("subgroup", {}).get("beta", 0.05)),
        opportunity=None,
        opportunity_alpha=float(cfg.get("subgroup", {}).get("opportunity_alpha", 1.3)),
        min_n=int(cfg.get("subgroup", {}).get("min_n", 25)),
    )
    sub_names = [s["name"] for s in subs]
    router = fit_router(
        y_tr,
        probs_tr,
        eom_tr,
        ref_name=ref,
        subgroup_names=sub_names,
        delta=float(rcfg.get("switch_delta", rcfg.get("delta", 0.02))),
        seed=cfg["seed"],
        z_score=float(rcfg.get("z_score", 0.0)),
        max_entropy_q=float(rcfg.get("max_entropy_q", 0.90)),
        entropy_threshold=entropy_thr,
        patient_ids=pids_tr,
        n_oof_splits=int(rcfg.get("n_oof_splits", 5)),
        probs_fit=probs_oof,
        eom_fit=eom_oof,
        min_n=int(rcfg.get("min_n", 30)),
        require_global_nonworse=bool(rcfg.get("require_global_nonworse", True)),
        global_slack=float(rcfg.get("global_slack", 0.01)),
    )
    srr_cert = apply_router(router, probs_cert, eom_cert, sub_names)
    ccfg = cfg.get("certify", {})
    certs = _cert_pair(
        y_cert,
        srr_cert["p"],
        probs_cert[ref],
        alpha=float(ccfg.get("alpha", 0.05)),
        n_boot=int(ccfg.get("n_boot", 800)),
        seed=cfg["seed"] + 11,
        gamma=gamma,
    )
    srr_te = apply_router(router, probs_te, eom_te, sub_names)
    test = {}
    for loss in ("nll", "brier"):
        d = case_losses(y_te, srr_te["p"], kind=loss) - case_losses(y_te, probs_te[ref], kind=loss)
        test[loss] = float(np.mean(d))
    return {
        "cohort": name,
        "ref_name": ref,
        "n_cert": int(len(y_cert)),
        "certs": certs,
        "test_delta": test,
    }


def _power_study(n_seeds: int, n: int, alpha: float, n_boot: int, sigma: float, gamma: float):
    mus = [0.0, -0.005, -0.01, -0.02, -0.05, -0.1]
    B_nll = difference_loss_bound(1e-6)
    B_bs = difference_brier_bound()
    rows = []
    for mu in mus:
        for loss, B in (("nll", B_nll), ("brier", B_bs)):
            passes_b = passes_f = passes_e = 0
            for i in range(n_seeds):
                rng = np.random.default_rng(70_000 + 41 * i + int(abs(mu) * 1e4))
                # Simulate bounded differences with mean ≈ μ (clip)
                d = np.clip(rng.normal(mu, sigma, size=n), -B, B)
                boot = certify_from_differences(
                    d, alpha=alpha, n_boot=n_boot, seed=i, method="bootstrap", bound=B, margin_gamma=gamma
                )
                form = certify_from_differences(
                    d, alpha=alpha, n_boot=0, seed=i, method="hoeffding", bound=B, margin_gamma=gamma
                )
                eb = certify_from_differences(
                    d, alpha=alpha, n_boot=0, seed=i, method="bernstein", bound=B, margin_gamma=gamma
                )
                passes_b += int(boot.certified)
                passes_f += int(form.certified)
                passes_e += int(eb.certified)
            rows.append(
                {
                    "loss": loss,
                    "B": B,
                    "true_mu": mu,
                    "n": n,
                    "P_boot": passes_b / n_seeds,
                    "P_formal": passes_f / n_seeds,
                    "P_eb": passes_e / n_seeds,
                    "role": "typeI" if mu >= -gamma else "power",
                }
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds-power", type=int, default=400)
    ap.add_argument("--n-cert-power", type=int, default=300)
    ap.add_argument("--out-dir", default="outputs/brier_cert")
    ap.add_argument("--skip-clinical", action="store_true")
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"
    paper.mkdir(parents=True, exist_ok=True)
    gamma = 0.0

    clinical = []
    if not args.skip_clinical:
        for name, cfgp in (
            ("METABRIC", "configs/metabric.yaml"),
            ("TCGA-BRCA", "configs/tcga.yaml"),
        ):
            print(f"=== clinical Brier/NLL cert: {name} ===")
            clinical.append(_clinical_holdout(cfgp, name, ROOT, gamma))

    print("=== synthetic power Brier vs NLL ===")
    power = _power_study(
        n_seeds=args.n_seeds_power,
        n=args.n_cert_power,
        alpha=0.05,
        n_boot=400,
        sigma=0.05,
        gamma=gamma,
    )

    payload = {
        "clinical": clinical,
        "power": power,
        "note": (
            "Brier Formal uses B=1; clipped-NLL Formal uses B≈13.8. "
            "Same gaussian_clip family as Boot-n study; not exact clinical d_i law."
        ),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    # Clinical table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Certification under clipped NLL ($B{\approx}13.8$) vs.\ Brier "
        r"($B{=}1$) on the same virgin Cert differences for uncapped \SRR\ vs.\ ref "
        r"($\gamma{=}0$). Formal/EB use Hoeffding and Maurer--Pontil UCBs. "
        r"Test $\Delta$ is the holdout mean loss difference (method$-$ref).}",
        r"\label{tab:brier_cert_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort & Loss & $B$ & $\bar D$ & $U_{\mathrm{Boot}}$ & Boot & "
        r"$U_{\mathrm{Formal}}$ & Formal & Test $\Delta$ \\",
        r"\midrule",
    ]
    for c in clinical:
        for loss in ("nll", "brier"):
            g = c["certs"][loss]
            lines.append(
                f"{c['cohort'] if loss=='nll' else ''} & {loss} & {g['B']:.3f} & "
                f"{g['mean_D']:.3f} & {g['U_boot']:.3f} & "
                f"{'PASS' if g['boot_pass'] else 'FAIL'} & "
                f"{g['U_formal']:.3f} & "
                f"{'PASS' if g['formal_pass'] else 'FAIL'} & "
                f"{c['test_delta'][loss]:.3f} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (out / "brier_cert_clinical.tex").write_text("\n".join(lines))
    (paper / "brier_cert_clinical.tex").write_text("\n".join(lines))

    # Power table (Formal only highlight)
    n_pow = args.n_cert_power
    n_seeds_p = args.n_seeds_power
    plines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{Synthetic Formal/Boot pass rates under clipped-NLL vs.\ Brier bounds "
            r"($n{=}"
            + str(n_pow)
            + r"$, "
            + str(n_seeds_p)
            + r" seeds, $\alpha{=}0.05$, "
            r"$\gamma{=}0$, $d_i\sim\mathcal{N}(\mu,0.05^{2})$ clipped to $[-B,B]$). "
            r"At $\mu{=}0$ rates are Type~I; for $\mu{<}0$ they are power. "
            r"Brier Formal ($B{=}1$) is dramatically less power-starved than NLL Formal "
            r"($B{\approx}13.8$).}"
        ),
        r"\label{tab:brier_cert_power}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Loss ($B$) & $\mu$ & $P_{\mathrm{Boot}}$ & $P_{\mathrm{Formal}}$ & $P_{\mathrm{EB}}$ & Role \\",
        r"\midrule",
    ]
    for r in power:
        lab = rf"{r['loss']} (${r['B']:.2f}$)"
        plines.append(
            f"{lab} & {r['true_mu']:.3f} & {r['P_boot']:.3f} & {r['P_formal']:.3f} & "
            f"{r['P_eb']:.3f} & {r['role']} \\\\"
        )
    plines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (out / "brier_cert_power.tex").write_text("\n".join(plines))
    (paper / "brier_cert_power.tex").write_text("\n".join(plines))
    print("Wrote", out / "summary.json")


if __name__ == "__main__":
    main()
