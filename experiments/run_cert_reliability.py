#!/usr/bin/env python3
"""Certification reliability / false-certification experiment.

Estimates Type-I (false certification) and power of the one-sided UCB gate
U_{1-α}(D)<0 under controlled synthetic policies:

  null_self       : π = ref                         (true D = 0)
  null_harmful    : π randomly worse                 (true D > 0)
  null_boundary   : π = ref + small harmful bias     (D ≈ +ε, non-degenerate)
  alt_srr         : train-fit SRR candidate          (planted recoverability)
  alt_effect_*    : scaled SRR–ref mixture sweep     (power curve)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle
from srr.certify import certify_recovery
from srr.data import assert_patient_level, generate_synthetic_cohort, patient_level_split
from srr.eom import build_eom_features, case_losses, screen_subgroups
from srr.oof import build_calibrated_oof_features
from srr.reference import select_reference
from srr.router import apply_router, fit_router

PRIMARY = ("lr", "gbm", "mlp")


def _one_seed(
    seed: int,
    cfg: dict,
    alpha: float,
    n_boot: int,
    cert_method: str,
    effect_scales: list[float],
) -> dict:
    cohort = generate_synthetic_cohort(n_patients=int(cfg["n_patients"]), seed=seed)
    ratios = tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    splits = patient_level_split(cohort.frame, ratios=ratios, seed=seed + 1)
    assert_patient_level(cohort.frame, splits)

    frame = cohort.frame
    feats = cohort.feature_cols
    X_tr = frame.loc[splits["train"], feats].to_numpy()
    y_tr = frame.loc[splits["train"], "y"].to_numpy()
    X_cal = frame.loc[splits["cal"], feats].to_numpy()
    y_cal = frame.loc[splits["cal"], "y"].to_numpy()
    X_cert = frame.loc[splits["cert"], feats].to_numpy()
    y_cert = frame.loc[splits["cert"], "y"].to_numpy()

    bundle = fit_baselines(X_tr, y_tr, seed=seed)
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg.get("calibration", "isotonic"))
    probs_cal = {k: predict_proba_bundle(bundle, X_cal, True)[k] for k in PRIMARY}
    ref, _ = select_reference(probs_cal, y_cal, configured=cfg.get("ref_name"))
    bundle.ref_name = ref

    probs_tr = {k: predict_proba_bundle(bundle, X_tr, True)[k] for k in PRIMARY}
    probs_cal = {k: predict_proba_bundle(bundle, X_cal, True)[k] for k in PRIMARY}
    probs_cert = {k: predict_proba_bundle(bundle, X_cert, True)[k] for k in PRIMARY}
    pids_tr = frame.loc[splits["train"], "patient_id"].to_numpy()
    probs_oof, eom_oof = build_calibrated_oof_features(
        frame.loc[splits["train"]],
        X_tr,
        y_tr,
        pids_tr,
        bundle,
        ref,
        seed=seed,
        n_splits=int(cfg.get("router", {}).get("n_oof_splits", 5)),
    )
    eom_tr = build_eom_features(frame.loc[splits["train"]], probs_tr, ref)
    eom_cal = build_eom_features(frame.loc[splits["cal"]], probs_cal, ref)
    eom_cert = build_eom_features(frame.loc[splits["cert"]], probs_cert, ref)

    loss_cal = case_losses(y_cal, probs_cal[ref])
    mat = np.column_stack([probs_cal[n] for n in PRIMARY])
    best = np.min(np.column_stack([case_losses(y_cal, mat[:, j]) for j in range(3)]), axis=1)
    sg = screen_subgroups(
        eom_cal,
        loss_cal,
        alpha=cfg["subgroup"]["alpha"],
        beta=cfg["subgroup"]["beta"],
        opportunity=loss_cal - best,
        opportunity_alpha=cfg["subgroup"].get("opportunity_alpha", 1.25),
        min_n=int(cfg["subgroup"].get("min_n", 25)),
    )
    sub_names = [s["name"] for s in sg[:8]]

    rcfg = cfg["router"]
    entropy_thr = float(
        np.quantile(eom_cal["u_entropy"].to_numpy(), float(rcfg.get("max_entropy_q", 0.95)))
    )
    router = fit_router(
        y_tr,
        probs_tr,
        eom_tr,
        ref_name=ref,
        subgroup_names=sub_names,
        delta=float(rcfg.get("switch_delta", rcfg.get("delta", 0.02))),
        seed=seed,
        z_score=float(rcfg.get("z_score", 0.0)),
        max_entropy_q=float(rcfg.get("max_entropy_q", 0.95)),
        min_n=int(rcfg.get("min_n", 30)),
        require_global_nonworse=bool(rcfg.get("require_global_nonworse", True)),
        global_slack=float(rcfg.get("global_slack", 0.02)),
        entropy_threshold=entropy_thr,
        patient_ids=pids_tr,
        n_oof_splits=int(rcfg.get("n_oof_splits", 5)),
        probs_fit=probs_oof,
        eom_fit=eom_oof,
    )
    srr_cert = apply_router(router, probs_cert, eom_cert, sub_names)
    p_ref = probs_cert[ref]
    pids = frame.loc[splits["cert"], "patient_id"].to_numpy()

    def _cert(p_cand):
        return certify_recovery(
            y_cert,
            p_cand,
            p_ref,
            patient_ids=pids,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed + 11,
            method=cert_method,
        )

    c_self = _cert(p_ref)

    losses = {n: case_losses(y_cert, probs_cert[n]).mean() for n in PRIMARY}
    worse = max(losses, key=losses.get)
    rng = np.random.default_rng(seed + 3)
    mix = p_ref.copy()
    flip = rng.random(len(mix)) < 0.85
    mix[flip] = probs_cert[worse][flip]
    c_harm = _cert(mix)

    # Non-degenerate boundary null: small fixed harmful shift toward worse model
    boundary = p_ref.copy()
    bflip = rng.random(len(boundary)) < 0.12
    boundary[bflip] = 0.92 * boundary[bflip] + 0.08 * probs_cert[worse][bflip]
    c_bound = _cert(boundary)

    c_alt = _cert(srr_cert["p"])

    effect_runs = {}
    for scale in effect_scales:
        if scale <= 0:
            continue
        blend = np.clip((1.0 - scale) * p_ref + scale * srr_cert["p"], 1e-6, 1 - 1e-6)
        c_eff = _cert(blend)
        effect_runs[f"alt_scale_{scale:.2f}"] = c_eff.to_dict() | {
            "emp_D": float(case_losses(y_cert, blend).mean() - case_losses(y_cert, p_ref).mean()),
            "scale": scale,
        }

    return {
        "seed": seed,
        "n_cert": int(len(y_cert)),
        "null_self": c_self.to_dict() | {"emp_D": 0.0},
        "null_harmful": c_harm.to_dict() | {
            "emp_D": float(case_losses(y_cert, mix).mean() - case_losses(y_cert, p_ref).mean())
        },
        "null_boundary": c_bound.to_dict() | {
            "emp_D": float(
                case_losses(y_cert, boundary).mean() - case_losses(y_cert, p_ref).mean()
            )
        },
        "alt_srr": c_alt.to_dict() | {
            "emp_D": float(
                case_losses(y_cert, srr_cert["p"]).mean() - case_losses(y_cert, p_ref).mean()
            )
        },
        "effect_scales": effect_runs,
    }


def _rate(rows, key):
    return float(np.mean([1.0 if r[key]["certified"] else 0.0 for r in rows]))


def _mean(rows, key, field):
    return float(np.mean([r[key][field] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-seeds", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=600)
    ap.add_argument("--method", default="combined")
    ap.add_argument(
        "--effect-scales",
        default="0.0,0.25,0.5,0.75,1.0",
        help="Comma-separated SRR blend scales for power curve",
    )
    ap.add_argument("--out", default="outputs/cert_reliability.json")
    ap.add_argument("--fig-out", default="outputs/cert_power_curve.png")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    scales = [float(x) for x in args.effect_scales.split(",") if x.strip()]
    rows = []
    for i in range(args.n_seeds):
        seed = int(cfg["seed"]) + 1000 * i
        rows.append(
            _one_seed(seed, cfg, args.alpha, args.n_boot, args.method, scales)
        )
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/{args.n_seeds}] done")

    power_curve = []
    for scale in scales:
        if scale <= 0:
            continue
        key = f"alt_scale_{scale:.2f}"
        power_curve.append(
            {
                "scale": scale,
                "power": float(
                    np.mean([1.0 if r["effect_scales"][key]["certified"] else 0.0 for r in rows])
                ),
                "mean_emp_D": float(
                    np.mean([r["effect_scales"][key]["emp_D"] for r in rows])
                ),
                "mean_U": float(np.mean([r["effect_scales"][key]["U"] for r in rows])),
            }
        )

    summary = {
        "alpha": args.alpha,
        "n_seeds": args.n_seeds,
        "n_boot": args.n_boot,
        "cert_method": args.method,
        "false_cert_rate_null_self": _rate(rows, "null_self"),
        "false_cert_rate_null_harmful": _rate(rows, "null_harmful"),
        "false_cert_rate_null_boundary": _rate(rows, "null_boundary"),
        "power_alt_srr": _rate(rows, "alt_srr"),
        "mean_U_null_self": _mean(rows, "null_self", "U"),
        "mean_U_null_harmful": _mean(rows, "null_harmful", "U"),
        "mean_U_null_boundary": _mean(rows, "null_boundary", "U"),
        "mean_U_alt_srr": _mean(rows, "alt_srr", "U"),
        "mean_emp_D_alt": _mean(rows, "alt_srr", "emp_D"),
        "mean_emp_D_harm": _mean(rows, "null_harmful", "emp_D"),
        "mean_emp_D_boundary": _mean(rows, "null_boundary", "emp_D"),
        "power_curve": power_curve,
        "note": (
            "False-cert rates should be ≤α under null_self; boundary null has small D>0. "
            "Power curve varies SRR blend scale."
        ),
        "runs": rows,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        xs = [p["scale"] for p in power_curve]
        ys = [p["power"] for p in power_curve]
        ax.plot(xs, ys, "o-", color="#5E81AC")
        ax.axhline(args.alpha, color="#888", ls="--", lw=1, label=f"α={args.alpha}")
        ax.set_xlabel("SRR blend scale (effect size)")
        ax.set_ylabel("Empirical power P(certify)")
        ax.set_title("Certification power vs effect size")
        ax.set_ylim(-0.02, 1.02)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ROOT / args.fig_out, dpi=160)
        plt.close()
        print(f"Wrote {ROOT / args.fig_out}")
    except Exception as e:
        print(f"Power curve figure skipped: {e}")

    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
