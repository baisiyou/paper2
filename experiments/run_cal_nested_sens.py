#!/usr/bin/env python3
"""Cal nested-split sensitivity: isotonic and mix-NLL on disjoint Cal halves.

Main-protocol Cal is shared (isotonic + mixture + ref selection). This script
splits Cal patients 50/50 (and the swap) so isotonic is fit on Cal-A and
simplex mixture-NLL is optimized on Cal-A-calibrated Cal-B. Router is not refit.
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


def _patient_half(frame, idx, seed: int, swap: bool):
    pids = np.unique(frame.loc[idx, "patient_id"].to_numpy())
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)
    mid = len(pids) // 2
    a, b = set(pids[:mid]), set(pids[mid:])
    if swap:
        a, b = b, a
    iso_idx = idx[frame.loc[idx, "patient_id"].isin(a).to_numpy()]
    mix_idx = idx[frame.loc[idx, "patient_id"].isin(b).to_numpy()]
    return iso_idx, mix_idx


def _eval(bundle, frame, feats, iso_idx, mix_idx, X_te, y_te, X_cert, y_cert, pids_cert, cfg, tag):
    method = cfg["calibration"]
    ccfg = cfg.get("certify") or {}
    gamma = float(ccfg.get("margin_gamma", 0.01))
    X_iso, y_iso = _slice(frame, iso_idx, feats)
    X_mix, y_mix = _slice(frame, mix_idx, feats)
    b = calibrate_predictions(bundle, X_iso, y_iso, method=method)
    probs_mix = predict_proba_bundle(b, X_mix, calibrated=True)
    ref, _ = select_reference({k: probs_mix[k] for k in PRIMARY}, y_mix, configured=cfg.get("ref_name"))
    P_mix = np.column_stack([probs_mix[n] for n in PRIMARY])
    w = fit_simplex_nll_weights(y_mix, P_mix)
    probs_te = predict_proba_bundle(b, X_te, calibrated=True)
    probs_cert = predict_proba_bundle(b, X_cert, calibrated=True)
    p_te = np.column_stack([probs_te[n] for n in PRIMARY]) @ w
    p_cert = np.column_stack([probs_cert[n] for n in PRIMARY]) @ w
    cert = certify_recovery(
        y_cert,
        p_cert,
        probs_cert[ref],
        patient_ids=pids_cert,
        alpha=float(ccfg.get("alpha", 0.05)),
        n_boot=int(ccfg.get("n_boot", 1000)),
        seed=int(cfg["seed"]) + 90,
        method="bootstrap",
        margin_gamma=gamma,
    )
    u = float(cert.U)
    return {
        "tag": tag,
        "n_iso": int(len(y_iso)),
        "n_mix": int(len(y_mix)),
        "ref": ref,
        "weights": {n: float(w[i]) for i, n in enumerate(PRIMARY)},
        "nll_ref": nll(y_te, probs_te[ref]),
        "nll_mix": nll(y_te, p_te),
        "delta_mix": nll(y_te, p_te) - nll(y_te, probs_te[ref]),
        "U_soft": u,
        "action_primary": "combine" if u < -gamma else "keep",
    }


def main():
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = cohort.feature_cols
    splits = patient_level_split(
        frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    assert_patient_level(frame, splits)
    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)
    X_cert, y_cert = _slice(frame, splits["cert"], feats)
    pids_cert = frame.loc[splits["cert"], "patient_id"].to_numpy()
    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])

    shared = _eval(
        bundle,
        frame,
        feats,
        splits["cal"],
        splits["cal"],
        X_te,
        y_te,
        X_cert,
        y_cert,
        pids_cert,
        cfg,
        "shared_cal",
    )
    iso_idx, mix_idx = _patient_half(frame, splits["cal"], seed=int(cfg["seed"]) + 13, swap=False)
    a = _eval(bundle, frame, feats, iso_idx, mix_idx, X_te, y_te, X_cert, y_cert, pids_cert, cfg, "nested_Aiso_Bmix")
    b = _eval(bundle, frame, feats, mix_idx, iso_idx, X_te, y_te, X_cert, y_cert, pids_cert, cfg, "nested_Biso_Amix")
    out = {"shared_cal": shared, "nested": [a, b]}
    dest = ROOT / "outputs" / "cal_nested_sens" / "summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
