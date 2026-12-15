#!/usr/bin/env python3
"""Extend METABRIC repeats to n_seeds without re-running existing seeds."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_metabric_repeats import PRIMARY_GAMMA  # noqa: E402
from run_pipeline import run_once  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.ensembles import fit_simplex_nll_weights  # noqa: E402
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.certify import certify_recovery  # noqa: E402
from srr.metrics import nll  # noqa: E402
from srr.reference import select_reference  # noqa: E402
from run_pipeline import PRIMARY, _slice  # noqa: E402


def _mix_soft(splits, cohort, cfg, seed: int) -> dict:
    frame = cohort.frame
    feats = cohort.feature_cols
    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_cal, y_cal = _slice(frame, splits["cal"], feats)
    X_cert, y_cert = _slice(frame, splits["cert"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)
    bundle = fit_baselines(X_tr, y_tr, seed=seed)
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])
    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_cal_p = {k: probs_cal[k] for k in PRIMARY}
    ref, _ = select_reference(probs_cal_p, y_cal, configured=cfg.get("ref_name"))
    probs_cert = predict_proba_bundle(bundle, X_cert, calibrated=True)
    probs_te = predict_proba_bundle(bundle, X_te, calibrated=True)
    P_cal = __import__("numpy").column_stack([probs_cal_p[n] for n in PRIMARY])
    w = fit_simplex_nll_weights(y_cal, P_cal)
    p_te = __import__("numpy").column_stack([probs_te[n] for n in PRIMARY]) @ w
    p_cert = __import__("numpy").column_stack([probs_cert[n] for n in PRIMARY]) @ w
    p_ref_te = probs_te[ref]
    p_ref_cert = probs_cert[ref]
    pids_cert = frame.loc[splits["cert"], "patient_id"].to_numpy()
    ccfg = cfg.get("certify") or {}
    gamma = float(ccfg.get("margin_gamma", 0.01))
    cert = certify_recovery(
        y_cert,
        p_cert,
        p_ref_cert,
        patient_ids=pids_cert,
        alpha=float(ccfg.get("alpha", 0.05)),
        n_boot=int(ccfg.get("n_boot", 1000)),
        seed=seed + 90,
        method="bootstrap",
        margin_gamma=gamma,
    )
    u_soft = float(cert.U)
    nll_ref = nll(y_te, p_ref_te)
    nll_mix = nll(y_te, p_te)
    return {
        "U_soft_mix": u_soft,
        "soft_gate_pass": bool(u_soft < -gamma),
        "nll_mix": nll_mix,
        "delta_mix_test": float(nll_mix - nll_ref),
        "delta_mix_improve": bool(nll_mix < nll_ref),
        "delta_mix_margin_improve": bool(nll_mix - nll_ref < -gamma),
    }


def _row_from_run(pl: dict, mix: dict) -> dict:
    m = pl["metrics"]
    nll_ref = float(m["ref"]["nll"])
    nll_srr = float(m["srr"]["nll"])
    delta_srr = nll_srr - nll_ref
    u_boot = pl.get("U_boot")
    gate_pass = bool(u_boot is not None and u_boot == u_boot and u_boot < -PRIMARY_GAMMA)
    mean_d_cert = (pl.get("certification") or {}).get("mean_D", pl.get("d_diagnostics", {}).get("mean"))
    soft_cert = (pl.get("certification_soft") or {}).get("weighted_ensemble") or {}
    delta_mix = mix.get("delta_mix_test", float("nan"))
    return {
        "seed": pl.get("seed"),
        "ref_name": pl.get("ref_name"),
        "n_cert": pl.get("n_cert"),
        "mean_D_cert": mean_d_cert,
        "U_boot": u_boot,
        "gate_pass": gate_pass,
        "U_soft_mix": mix.get("U_soft_mix", soft_cert.get("U")),
        "soft_gate_pass": mix.get("soft_gate_pass", False),
        "mean_D_soft_cert": soft_cert.get("mean_D"),
        "delta_srr_test": delta_srr,
        "delta_mix_test": delta_mix,
        "delta_srr_improve": bool(delta_srr < 0),
        "delta_mix_improve": mix.get("delta_mix_improve", bool(delta_mix < 0) if delta_mix == delta_mix else False),
        "delta_mix_margin_improve": mix.get(
            "delta_mix_margin_improve",
            bool(delta_mix < -PRIMARY_GAMMA) if delta_mix == delta_mix else False,
        ),
        "nll_ref": nll_ref,
        "nll_srr": nll_srr,
        "nll_mix": mix.get("nll_mix"),
        "nll_stacking": m.get("stacking", {}).get("nll"),
        "nll_crr": m.get("crr", {}).get("nll"),
        "delta_crr_test": float(m["crr"]["nll"] - nll_ref),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/metabric.yaml")
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out-dir", default="outputs/metabric_repeats")
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((ROOT / args.config).read_text())
    base["leakage_control"] = False
    cohort = load_cohort_from_config(base, ROOT)

    rows: list[dict] = []
    for i in range(args.n_seeds):
        seed = args.seed_base + 17 * i
        path = out / f"seed_{seed}.json"
        if path.exists():
            rows.append(json.loads(path.read_text()))
            continue
        print(f"[new {i+1}/{args.n_seeds}] seed={seed}")
        cfg = copy.deepcopy(base)
        cfg["seed"] = seed
        splits = patient_level_split(
            cohort.frame,
            seed=seed,
            ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
        )
        assert_patient_level(cohort.frame, splits)
        pl = run_once(splits, cohort, cfg, tag=f"mb_rep_{seed}")
        pl["seed"] = seed
        mix = _mix_soft(splits, cohort, cfg, seed)
        row = _row_from_run(pl, mix)
        rows.append(row)
        path.write_text(json.dumps(row, indent=2, default=str))

    import numpy as np
    import run_metabric_repeats as rmr

    passes = [r for r in rows if r["gate_pass"]]
    fails = [r for r in rows if not r["gate_pass"]]
    d_srr = np.array([r["delta_srr_test"] for r in rows], dtype=float)
    d_srr_pass = np.array([r["delta_srr_test"] for r in passes], dtype=float) if passes else np.array([])
    d_srr_fail = np.array([r["delta_srr_test"] for r in fails], dtype=float) if fails else np.array([])
    xs = np.array([r["mean_D_cert"] for r in rows], dtype=float)
    ys = d_srr
    mask = np.isfinite(xs) & np.isfinite(ys)
    corr = float(np.corrcoef(xs[mask], ys[mask])[0, 1]) if mask.sum() >= 3 else float("nan")
    n_pass = len(passes)
    k_pass_improve = int(sum(r["delta_srr_improve"] for r in passes))
    k_fail_improve = int(sum(r["delta_srr_improve"] for r in fails))
    boot_ci = rmr._bootstrap_conditional(rows, n_boot=2000, seed=args.seed_base)
    soft_passes = [r for r in rows if r["soft_gate_pass"]]
    soft_fails = [r for r in rows if not r["soft_gate_pass"]]
    d_mix = np.array([r["delta_mix_test"] for r in rows], dtype=float)
    d_mix_pass = np.array([r["delta_mix_test"] for r in soft_passes], dtype=float) if soft_passes else np.array([])
    d_mix_fail = np.array([r["delta_mix_test"] for r in soft_fails], dtype=float) if soft_fails else np.array([])
    n_soft_pass = len(soft_passes)
    xs_soft = np.array([r.get("mean_D_soft_cert") or np.nan for r in rows], dtype=float)
    mask_soft = np.isfinite(xs_soft) & np.isfinite(d_mix)
    corr_soft = (
        float(np.corrcoef(xs_soft[mask_soft], d_mix[mask_soft])[0, 1])
        if mask_soft.sum() >= 3
        else float("nan")
    )
    k_soft_pass_improve = int(sum(r["delta_mix_improve"] for r in soft_passes))
    k_soft_fail_improve = int(sum(r["delta_mix_improve"] for r in soft_fails))
    k_soft_pass_margin = int(sum(r["delta_mix_margin_improve"] for r in soft_passes))
    k_soft_fail_margin = int(sum(r["delta_mix_margin_improve"] for r in soft_fails))

    def _safe_mean(a):
        return float(np.mean(a)) if len(a) else float("nan")

    def _frac_neg(a):
        return float(np.mean(a < 0)) if len(a) else float("nan")

    def _frac_lt(a, thr):
        return float(np.mean(a < thr)) if len(a) else float("nan")

    agg = {
        "n_seeds": len(rows),
        "seed_base": args.seed_base,
        "primary_gamma": PRIMARY_GAMMA,
        "P_gate_pass": float(n_pass / len(rows)),
        "P_srr_improve": _frac_neg(d_srr),
        "P_srr_improve_given_pass": _frac_neg(d_srr_pass),
        "P_srr_improve_given_fail": _frac_neg(d_srr_fail),
        "P_srr_harm_given_pass": float(np.mean(d_srr_pass > 0)) if len(d_srr_pass) else float("nan"),
        "E_delta_srr": _safe_mean(d_srr),
        "E_delta_srr_given_pass": _safe_mean(d_srr_pass),
        "E_delta_srr_given_fail": _safe_mean(d_srr_fail),
        "corr_cert_meanD_delta_srr": corr,
        "n_pass": n_pass,
        "n_fail": len(fails),
        "wilson_P_srr_improve_given_pass": list(rmr._wilson_ci(k_pass_improve, n_pass)) if n_pass else [float("nan")] * 2,
        "wilson_P_srr_improve_given_fail": list(rmr._wilson_ci(k_fail_improve, len(fails))) if fails else [float("nan")] * 2,
        "beta_P_srr_improve_given_pass": list(rmr._beta_binomial_ci(k_pass_improve, n_pass)) if n_pass else [float("nan")] * 2,
        "beta_P_srr_improve_given_fail": list(rmr._beta_binomial_ci(k_fail_improve, len(fails))) if fails else [float("nan")] * 2,
        "bootstrap_ci": boot_ci,
        "mean_stacking_nll": _safe_mean(np.array([r["nll_stacking"] for r in rows], dtype=float)),
        "mean_srr_nll": _safe_mean(np.array([r["nll_srr"] for r in rows], dtype=float)),
        "mean_ref_nll": _safe_mean(np.array([r["nll_ref"] for r in rows], dtype=float)),
        "mean_mix_nll": _safe_mean(np.array([r["nll_mix"] for r in rows], dtype=float)),
        "P_soft_gate_pass": float(n_soft_pass / len(rows)),
        "P_mix_improve": _frac_neg(d_mix),
        "P_mix_improve_given_soft_pass": _frac_neg(d_mix_pass),
        "P_mix_improve_given_soft_fail": _frac_neg(d_mix_fail),
        "P_mix_margin_improve": _frac_lt(d_mix, -PRIMARY_GAMMA),
        "P_mix_margin_improve_given_soft_pass": _frac_lt(d_mix_pass, -PRIMARY_GAMMA),
        "P_mix_margin_improve_given_soft_fail": _frac_lt(d_mix_fail, -PRIMARY_GAMMA),
        "E_delta_mix": _safe_mean(d_mix),
        "E_delta_mix_given_soft_pass": _safe_mean(d_mix_pass),
        "E_delta_mix_given_soft_fail": _safe_mean(d_mix_fail),
        "corr_soft_meanD_delta_mix": corr_soft,
        "n_soft_pass": n_soft_pass,
        "wilson_P_mix_improve_given_soft_pass": list(rmr._wilson_ci(k_soft_pass_improve, n_soft_pass)) if n_soft_pass else [float("nan")] * 2,
        "wilson_P_mix_improve_given_soft_fail": list(rmr._wilson_ci(k_soft_fail_improve, len(soft_fails))) if soft_fails else [float("nan")] * 2,
        "wilson_P_mix_margin_improve_given_soft_pass": list(rmr._wilson_ci(k_soft_pass_margin, n_soft_pass)) if n_soft_pass else [float("nan")] * 2,
        "wilson_P_mix_margin_improve_given_soft_fail": list(rmr._wilson_ci(k_soft_fail_margin, len(soft_fails))) if soft_fails else [float("nan")] * 2,
    }
    (out / "summary.json").write_text(json.dumps({"aggregate": agg, "rows": rows}, indent=2, default=str))
    print(f"Wrote {len(rows)} seeds; hard pass {n_pass}/{len(rows)}; soft {n_soft_pass}/{len(rows)}")


if __name__ == "__main__":
    main()
