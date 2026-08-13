#!/usr/bin/env python3
"""Recompute simplex mixture-NLL on existing METABRIC 100-split seeds.

Does not refit the router. Hard CRR rows in summary.json are left unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import PRIMARY, _slice  # noqa: E402
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.certify import certify_recovery  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.ensembles import fit_simplex_nll_weights  # noqa: E402
from srr.metrics import nll  # noqa: E402
from srr.reference import select_reference  # noqa: E402


def _mix_once(splits, cohort, cfg, tag: str) -> dict:
    frame = cohort.frame
    feats = cohort.feature_cols
    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_cal, y_cal = _slice(frame, splits["cal"], feats)
    X_cert, y_cert = _slice(frame, splits["cert"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)

    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])
    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_cal_p = {k: probs_cal[k] for k in PRIMARY}
    ref, _ = select_reference(probs_cal_p, y_cal, configured=cfg.get("ref_name"))
    probs_cert = predict_proba_bundle(bundle, X_cert, calibrated=True)
    probs_te = predict_proba_bundle(bundle, X_te, calibrated=True)
    P_cal = np.column_stack([probs_cal_p[n] for n in PRIMARY])
    w = fit_simplex_nll_weights(y_cal, P_cal)
    p_te = np.column_stack([probs_te[n] for n in PRIMARY]) @ w
    p_cert = np.column_stack([probs_cert[n] for n in PRIMARY]) @ w
    p_ref_te = probs_te[ref]
    p_ref_cert = probs_cert[ref]
    pids_cert = frame.loc[splits["cert"], "patient_id"].to_numpy()
    ccfg = cfg.get("certify") or {}
    cert = certify_recovery(
        y_cert,
        p_cert,
        p_ref_cert,
        patient_ids=pids_cert,
        alpha=float(ccfg.get("alpha", 0.05)),
        n_boot=int(ccfg.get("n_boot", 1000)),
        seed=int(cfg["seed"]) + 90,
        method="bootstrap",
        margin_gamma=float(ccfg.get("margin_gamma", 0.01)),
    )
    u = float(cert.U)
    gamma = float(ccfg.get("margin_gamma", 0.01))
    return {
        "ref_name_mix": ref,
        "nll_ref_re": nll(y_te, p_ref_te),
        "nll_mix": nll(y_te, p_te),
        "U_soft_mix": u,
        "soft_pass_gamma0": bool(u < 0.0),
        "soft_pass_primary": bool(u < -gamma),
        "mix_weights": {n: float(w[i]) for i, n in enumerate(PRIMARY)},
    }


def main():
    summary_path = ROOT / "outputs" / "metabric_repeats" / "summary.json"
    payload = json.loads(summary_path.read_text())
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cfg["leakage_control"] = False
    print("Loading METABRIC cohort once...")
    cohort = load_cohort_from_config(cfg, ROOT)
    rows = payload["rows"]
    n = len(rows)
    for i, row in enumerate(rows):
        seed = int(row["seed"])
        print(f"[{i+1}/{n}] seed={seed}", flush=True)
        cfg_i = dict(cfg)
        cfg_i["seed"] = seed
        splits = patient_level_split(
            cohort.frame,
            seed=seed,
            ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
        )
        assert_patient_level(cohort.frame, splits)
        out = _mix_once(splits, cohort, cfg_i, tag=f"mix_{seed}")
        row.update(out)
        # Pair mix vs the re-fit ref on the same Test; stored nll_ref is the table's ref.
        row["delta_mix"] = float(row["nll_mix"] - row["nll_ref_re"])
        (ROOT / "outputs" / "metabric_repeats" / f"seed_{seed}.json").write_text(
            json.dumps(row, indent=2, default=str)
        )
    summary_path.write_text(json.dumps(payload, indent=2, default=str))
    n_imp = sum(1 for r in rows if r["delta_mix"] < 0)
    n_pass = sum(1 for r in rows if r["soft_pass_primary"])
    mean_mix = float(np.mean([r["nll_mix"] for r in rows]))
    mean_d = float(np.mean([r["delta_mix"] for r in rows]))
    print(
        json.dumps(
            {
                "n": n,
                "n_delta_mix_neg": n_imp,
                "mean_delta_mix": mean_d,
                "mean_nll_mix": mean_mix,
                "n_soft_pass_primary": n_pass,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
