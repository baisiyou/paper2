#!/usr/bin/env python3
"""Run SRR pipeline with RIC Oracles, strong baselines, conditional-regret routing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle, with_ref_calibration
from srr.cohort_io import load_cohort_from_config
from srr.data import (
    admission_level_split,
    assert_patient_level,
    patient_level_split,
    patient_stratified_kfold,
)
from srr.certify import apply_certification, certify_both_gates, certify_recovery
from srr.ensembles import fit_ensembles, predict_ensembles
from srr.eom import build_eom_features, case_losses, screen_subgroups
from srr.metrics import evaluate_probs, gap_closed, paired_bootstrap_delta
from srr.oof import build_calibrated_oof_features
from srr.oracle import gap_closed_learnable, opportunity_decomposition, oracle_losses, recoverable_gap
from srr.reference import select_reference
from srr.router import apply_router, fit_router, random_switch, uncertainty_gate_switch


PRIMARY = ("lr", "gbm", "mlp")


def _fmt(x):
    try:
        return f"{float(x):.4f}"
    except Exception:
        return "nan"


def _slice(frame, idx, cols):
    return frame.loc[idx, cols].to_numpy(), frame.loc[idx, "y"].to_numpy()


def _optional_col(frame, idx, name):
    if name not in frame.columns:
        return None
    return frame.loc[idx, name].to_numpy()


def run_once(splits, cohort, cfg, tag: str) -> dict:
    """One split evaluation with clean Cert.

    Roles (patient-disjoint):
      train — fit baselines + router
      cal   — calibration, subgroup screen, ensembles, RIC budget
      cert  — certification ONLY (never used for fitting/tuning)
      test  — final metrics
    """
    frame = cohort.frame
    feats = cohort.feature_cols
    if "cal" not in splits or "cert" not in splits:
        raise ValueError(
            "CRR requires 4-way splits with keys train/cal/cert/test; "
            "refusing to certify on a reused validation fold."
        )
    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_cal, y_cal = _slice(frame, splits["cal"], feats)
    X_cert, y_cert = _slice(frame, splits["cert"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)
    if len(y_cert) < (5 if cfg.get("role") == "stress_small_n" else 10):
        raise ValueError(f"[{tag}] cert set too small (n={len(y_cert)}); check split ratios")

    pca_dim = cfg.get("pca_dim")
    if pca_dim:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        n_comp = min(int(pca_dim), X_tr_s.shape[0] - 1, X_tr_s.shape[1])
        pca = PCA(n_components=n_comp, random_state=cfg["seed"])
        X_tr = pca.fit_transform(X_tr_s)
        X_cal = pca.transform(scaler.transform(X_cal))
        X_cert = pca.transform(scaler.transform(X_cert))
        X_te = pca.transform(scaler.transform(X_te))

    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    # Calibrate on CAL only — never on Cert.
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])

    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_cal_p = {k: probs_cal[k] for k in PRIMARY}
    ref, ref_rule = select_reference(
        probs_cal_p, y_cal, configured=cfg.get("ref_name")
    )
    ref_calibrated = bool(cfg.get("ref_calibrated", True))
    if not ref_calibrated:
        ref_rule = f"{ref_rule},uncalibrated"
    bundle.ref_name = ref

    probs_tr = predict_proba_bundle(bundle, X_tr, calibrated=True)
    probs_cert = predict_proba_bundle(bundle, X_cert, calibrated=True)
    probs_te = predict_proba_bundle(bundle, X_te, calibrated=True)
    probs_tr_p = {k: probs_tr[k] for k in PRIMARY}
    probs_cert_p = {k: probs_cert[k] for k in PRIMARY}
    probs_te_p = {k: probs_te[k] for k in PRIMARY}
    probs_cal_p = with_ref_calibration(
        bundle, probs_cal_p, X_cal, ref, ref_calibrated=ref_calibrated
    )
    probs_tr_p = with_ref_calibration(
        bundle, probs_tr_p, X_tr, ref, ref_calibrated=ref_calibrated
    )
    probs_cert_p = with_ref_calibration(
        bundle, probs_cert_p, X_cert, ref, ref_calibrated=ref_calibrated
    )
    probs_te_p = with_ref_calibration(
        bundle, probs_te_p, X_te, ref, ref_calibrated=ref_calibrated
    )

    pids_tr = frame.loc[splits["train"], "patient_id"].to_numpy()
    probs_oof_tr, eom_oof_tr = build_calibrated_oof_features(
        frame.loc[splits["train"]],
        X_tr,
        y_tr,
        pids_tr,
        bundle,
        ref,
        seed=cfg["seed"],
        n_splits=int(cfg.get("router", {}).get("n_oof_splits", 5)),
    )

    eom_tr = build_eom_features(frame.loc[splits["train"]], probs_tr_p, ref)
    eom_cal = build_eom_features(frame.loc[splits["cal"]], probs_cal_p, ref)
    eom_cert = build_eom_features(frame.loc[splits["cert"]], probs_cert_p, ref)
    eom_te = build_eom_features(frame.loc[splits["test"]], probs_te_p, ref)

    loss_cal = case_losses(y_cal, probs_cal_p[ref])
    mat_cal = np.column_stack([probs_cal_p[n] for n in PRIMARY])
    best_loss_cal = np.min(
        np.column_stack([case_losses(y_cal, mat_cal[:, j]) for j in range(mat_cal.shape[1])]),
        axis=1,
    )
    opportunity_cal = loss_cal - best_loss_cal
    sg_cfg = cfg["subgroup"]
    subgroups = screen_subgroups(
        eom_cal,
        loss_cal,
        alpha=sg_cfg["alpha"],
        beta=sg_cfg["beta"],
        opportunity=opportunity_cal,
        opportunity_alpha=sg_cfg.get("opportunity_alpha", 1.25),
        min_n=int(sg_cfg.get("min_n", 25)),
    )
    sub_names = [s["name"] for s in subgroups[:12]]
    print(
        f"[{tag}] ref={ref} ({ref_rule}) n_tr={len(y_tr)} n_cal={len(y_cal)} "
        f"n_cert={len(y_cert)} n_te={len(y_te)} subgroups={sub_names[:5]}"
    )

    # Ensembles / fusion tuned on CAL only (primary weights = simplex mixture-NLL)
    ens = fit_ensembles(y_cal, probs_cal_p, eom_cal, seed=cfg["seed"], primary=PRIMARY)
    ens_te = predict_ensembles(ens, probs_te_p, eom_te)
    ens_cert = predict_ensembles(ens, probs_cert_p, eom_cert)
    wdiag = ens.weight_diagnostics or {}
    print(
        f"[{tag}] mix-NLL w={ens.weights} CalNLL={wdiag.get('cal_nll_simplex')} "
        f"exp-NLL w={ens.weights_exp} CalNLL={wdiag.get('cal_nll_exp')} "
        f"uniform CalNLL={wdiag.get('cal_nll_uniform')}"
    )

    p_true = _optional_col(frame, splits["test"], "p_true")
    p_true_tr = _optional_col(frame, splits["train"], "p_true")
    p_true_cal = _optional_col(frame, splits["cal"], "p_true")
    expert_probs = None
    if "expert_a" in frame.columns and "expert_b" in frame.columns:
        ea = frame.loc[splits["test"], "expert_a"].to_numpy().astype(float)
        eb = frame.loc[splits["test"], "expert_b"].to_numpy().astype(float)
        if ea.max() + eb.max() > 0:
            expert_probs = {"expert_a": ea * 0.7 + 0.15, "expert_b": eb * 0.7 + 0.15}

    # RIC* = train ∪ cal (NOT cert). RIC budget = cal only.
    probs_star = {k: np.concatenate([probs_tr_p[k], probs_cal_p[k]]) for k in PRIMARY}
    eom_star = pd.concat([eom_tr, eom_cal], axis=0)
    y_star = np.concatenate([y_tr, y_cal])
    p_true_star = None
    if p_true_tr is not None and p_true_cal is not None:
        p_true_star = np.concatenate([p_true_tr, p_true_cal])

    pids_star = np.concatenate([
        frame.loc[splits["train"], "patient_id"].to_numpy(),
        frame.loc[splits["cal"], "patient_id"].to_numpy(),
    ])
    pids_cal = frame.loc[splits["cal"], "patient_id"].to_numpy()

    oracle_te = oracle_losses(
        y_te,
        probs_te_p,
        ref_name=ref,
        p_true=p_true,
        expert_probs=expert_probs,
        eom=eom_te,
        probs_train=probs_cal_p,
        eom_train=eom_cal,
        y_train=y_cal,
        p_true_train=p_true_cal,
        probs_star=probs_star,
        eom_star=eom_star,
        y_star=y_star,
        p_true_star=p_true_star,
        patient_ids_star=pids_star,
        patient_ids_cal=pids_cal,
        n_oof_splits=int(cfg.get("router", {}).get("n_oof_splits", 5)),
    )
    decomp = opportunity_decomposition(oracle_te, metric="nll")
    gap = recoverable_gap(oracle_te, metric="nll")
    print(
        f"[{tag}] ladder Δpop_hat={_fmt(decomp.get('delta_pop_hat'))} "
        f"Δpop_cert={_fmt(decomp.get('delta_pop'))} "
        f"Δfs_hat={_fmt(decomp.get('delta_fs_hat'))} "
        f"Δest={_fmt(decomp.get('delta_est'))} "
        f"Δinfo={_fmt(decomp.get('delta_info'))} "
        f"RIC*≼ref={decomp.get('ric_star_dominates_ref')}"
    )

    rcfg = cfg["router"]
    entropy_thr = float(
        np.quantile(eom_cal["u_entropy"].to_numpy(), float(rcfg.get("max_entropy_q", 0.90)))
    )
    pids_tr = frame.loc[splits["train"], "patient_id"].to_numpy()
    router = fit_router(
        y_tr,
        probs_tr_p,
        eom_tr,
        ref_name=ref,
        subgroup_names=sub_names,
        delta=float(rcfg.get("switch_delta", rcfg.get("delta", 0.02))),
        seed=cfg["seed"],
        model_type=rcfg.get("model", "gbm"),
        min_n=int(rcfg.get("min_n", 30)),
        require_global_nonworse=bool(rcfg.get("require_global_nonworse", True)),
        global_slack=float(rcfg.get("global_slack", 0.01)),
        min_gate_n=int(rcfg.get("min_gate_n", 80)),
        z_score=float(rcfg.get("z_score", 1.0)),
        max_entropy_q=float(rcfg.get("max_entropy_q", 0.90)),
        entropy_threshold=entropy_thr,
        patient_ids=pids_tr,
        n_oof_splits=int(rcfg.get("n_oof_splits", 5)),
        probs_fit=probs_oof_tr,
        eom_fit=eom_oof_tr,
    )
    print(
        f"[{tag}] router={router.kind} specialists_diag={router.specialist} "
        f"global_alt={router.global_alt} switch_delta={router.switch_delta}"
    )
    srr_te = apply_router(router, probs_te_p, eom_te, sub_names)
    srr_cert = apply_router(router, probs_cert_p, eom_cert, sub_names)

    ccfg = cfg.get("certify") or {}
    certify_on = bool(ccfg.get("enabled", True))
    alpha = float(ccfg.get("alpha", 0.05))
    n_boot_c = int(ccfg.get("n_boot", cfg.get("bootstrap", {}).get("n_boot", 1000)))
    fallback_mode = str(ccfg.get("fallback", "ref"))
    margin_gamma = float(ccfg.get("margin_gamma", 0.0))
    pids_cert = frame.loc[splits["cert"], "patient_id"].to_numpy()

    # Always compute BOTH certificates; deploy with CRR-Boot only.
    cert_srr = certify_recovery(
        y_cert,
        srr_cert["p"],
        probs_cert_p[ref],
        patient_ids=pids_cert,
        alpha=alpha,
        n_boot=n_boot_c,
        seed=cfg["seed"] + 77,
        method="bootstrap",
        margin_gamma=margin_gamma,
    )
    cert_formal = certify_recovery(
        y_cert,
        srr_cert["p"],
        probs_cert_p[ref],
        patient_ids=pids_cert,
        alpha=alpha,
        n_boot=0,
        seed=cfg["seed"] + 77,
        method="hoeffding",
        margin_gamma=margin_gamma,
    )
    from srr.certify import clipping_sensitivity

    clip_sens = clipping_sensitivity(
        y_cert,
        srr_cert["p"],
        probs_cert_p[ref],
        patient_ids=pids_cert,
        alpha=alpha,
        n_boot=n_boot_c,
        seed=cfg["seed"] + 77,
    )
    paired = {
        "crr_boot": cert_srr.to_dict(),
        "crr_formal": cert_formal.to_dict(),
        "clipping_sensitivity": clip_sens,
        "deploy_policy": "CRR-Boot",
    }
    # Pre-fixed soft candidates: separate virgin-Cert audits (not multi-arm selection).
    soft_cert = {}
    for i, soft_name in enumerate(("stacking", "weighted_ensemble", "moe_gate")):
        if soft_name not in ens_cert:
            continue
        soft_cert[soft_name] = certify_recovery(
            y_cert,
            ens_cert[soft_name],
            probs_cert_p[ref],
            patient_ids=pids_cert,
            alpha=alpha,
            n_boot=n_boot_c,
            seed=cfg["seed"] + 90 + i,
            method="bootstrap",
            margin_gamma=margin_gamma,
        ).to_dict()
        soft_cert[soft_name]["action_gamma0"] = (
            "combine" if float(soft_cert[soft_name]["U"]) < 0.0 else "keep"
        )
        soft_cert[soft_name]["action_primary"] = (
            "combine"
            if float(soft_cert[soft_name]["U"]) < -margin_gamma
            else "keep"
        )
    p_fallback = None
    fallback_name = "ref"
    cert_fallback = None
    if (not cert_srr.certified) and fallback_mode == "stacking" and "stacking" in ens_cert:
        # Stacking was fit on Cal; still certify on virgin Cert.
        cert_fallback = certify_recovery(
            y_cert,
            ens_cert["stacking"],
            probs_cert_p[ref],
            patient_ids=pids_cert,
            alpha=alpha,
            n_boot=n_boot_c,
            seed=cfg["seed"] + 78,
            method="bootstrap",
            margin_gamma=margin_gamma,
        )
        if cert_fallback.certified:
            p_fallback = ens_te["stacking"]
            fallback_name = "stacking"

    if certify_on:
        crr = apply_certification(
            cert_srr,
            srr_te["p"],
            probs_te_p[ref],
            p_fallback=p_fallback,
            fallback_name=fallback_name,
        )
    else:
        crr = {
            "p": srr_te["p"],
            "deployed": "candidate",
            "certified": True,
            "B_cert": float("nan"),
            "U": float("nan"),
            "mean_D": float("nan"),
            "fallback": None,
        }
    print(
        f"[{tag}] CRR-Boot U={_fmt(cert_srr.U)} B={_fmt(cert_srr.B_cert)} "
        f"cert={cert_srr.certified} | CRR-Formal U={_fmt(cert_formal.U)} "
        f"B={_fmt(cert_formal.B_cert)} cert={cert_formal.certified} "
        f"deployed={crr['deployed']} max|d|={_fmt((cert_srr.diagnostics or {}).get('max_abs'))}"
    )

    # Keep va aliases for downstream code that still says val_best etc.
    y_va, probs_va_p, eom_va = y_cal, probs_cal_p, eom_cal
    ens_va = predict_ensembles(ens, probs_cal_p, eom_cal)

    unc = uncertainty_gate_switch(y_te, probs_te_p, eom_te, ref)
    rnd = random_switch(
        probs_te_p, ref, switch_rate=max(srr_te["switch_rate"], 0.05), seed=cfg["seed"]
    )

    rows = {}
    for name in PRIMARY:
        rows[name] = evaluate_probs(y_te, probs_te_p[name])
    rows["ref"] = evaluate_probs(y_te, probs_te_p[ref])
    rows["O1_perfect"] = oracle_te["O1_perfect"]
    rows["O1_bayes"] = oracle_te.get("O1_bayes") or {
        "nll": float("nan"),
        "brier": float("nan"),
        "auroc": float("nan"),
        "ece": float("nan"),
    }
    rows["O2_expert"] = oracle_te.get("O2_expert") or {
        "nll": float("nan"),
        "brier": float("nan"),
        "auroc": float("nan"),
        "ece": float("nan"),
    }
    rows["O3_hindsight"] = oracle_te["O3_hindsight"]
    rows["O3_best"] = oracle_te["O3_hindsight"]
    rows["O_RIC"] = oracle_te.get("O_RIC") or dict(rows["ref"])
    rows["O_RIC_star"] = oracle_te.get("O_RIC_star") or oracle_te.get("O_RIC_star_x") or dict(rows["ref"])
    if "O_RIC_star_x" in oracle_te:
        rows["O_RIC_star_x"] = oracle_te["O_RIC_star_x"]
    for k, p in ens_te.items():
        rows[k] = evaluate_probs(y_te, p)
    rows["uncertainty_gate"] = evaluate_probs(y_te, unc["p"])
    rows["random_switch"] = evaluate_probs(y_te, rnd["p"])
    rows["srr"] = evaluate_probs(y_te, srr_te["p"])  # uncapped ablation
    rows["crr"] = evaluate_probs(y_te, crr["p"])  # certified deployable policy

    val_nlls = {n: evaluate_probs(y_va, probs_va_p[n])["nll"] for n in PRIMARY}
    val_best = min(val_nlls, key=val_nlls.get)
    rows["val_best"] = evaluate_probs(y_te, probs_te_p[val_best])
    rows["gbm"] = rows["gbm"]

    pids = frame.loc[splits["test"], "patient_id"].to_numpy()
    # Paired ΔNLL = NLL(method) − NLL(ref); negative ⇒ method better than ref.
    pred_for_boot = {
        "lr": probs_te_p.get("lr"),
        "gbm": probs_te_p.get("gbm"),
        "mlp": probs_te_p.get("mlp"),
        "val_best": probs_te_p[val_best],
        "srr": srr_te["p"],
        "crr": crr["p"],
        "uncertainty_gate": unc["p"],
        "random_switch": rnd["p"],
        "O3_hindsight": oracle_te.get("O3_p"),
        "O_RIC": oracle_te.get("O_RIC_p"),
        "O_RIC_star": oracle_te.get("O_RIC_star_p"),
    }
    for k, p in ens_te.items():
        pred_for_boot[k] = p
    bootstrap_vs_ref = {}
    for i, (name, p) in enumerate(pred_for_boot.items()):
        if p is None:
            continue
        bootstrap_vs_ref[name] = paired_bootstrap_delta(
            y_te,
            p,
            probs_te_p[ref],
            patient_ids=pids,
            metric="nll",
            n_boot=cfg["bootstrap"]["n_boot"],
            seed=cfg["seed"] + 10 + i,
        )
    boot = {
        "delta": -bootstrap_vs_ref["crr"]["delta"],
        "ci95": (
            -bootstrap_vs_ref["crr"]["ci95"][1],
            -bootstrap_vs_ref["crr"]["ci95"][0],
        ),
        "metric": "nll",
        "n_boot": cfg["bootstrap"]["n_boot"],
        "note": "legacy: ref−CRR",
    }
    boot_vs_valbest = paired_bootstrap_delta(
        y_te, crr["p"], probs_te_p[val_best], patient_ids=pids, metric="nll",
        n_boot=cfg["bootstrap"]["n_boot"], seed=cfg["seed"] + 1,
    )
    boot_vs_stack = None
    if "stacking" in ens_te:
        boot_vs_stack = paired_bootstrap_delta(
            y_te, crr["p"], ens_te["stacking"], patient_ids=pids, metric="nll",
            n_boot=cfg["bootstrap"]["n_boot"], seed=cfg["seed"] + 2,
        )

    l_ref = rows["ref"]["nll"]
    l_ric = rows["O_RIC"]["nll"]
    l_ric_star = rows["O_RIC_star"]["nll"]
    l_h = rows["O3_hindsight"]["nll"]
    l_srr = rows["srr"]["nll"]
    l_crr = rows["crr"]["nll"]

    def _closed(method_key):
        return gap_closed_learnable(l_ref, rows[method_key]["nll"], l_ric)

    cert_d = case_losses(y_cert, srr_cert["p"]) - case_losses(y_cert, probs_cert_p[ref])
    cert_d_brier = case_losses(y_cert, srr_cert["p"], kind="brier") - case_losses(
        y_cert, probs_cert_p[ref], kind="brier"
    )

    return {
        "tag": tag,
        "ref_name": ref,
        "ref_rule": ref_rule,
        "router_kind": router.kind,
        "specialists": router.specialist,
        "global_alt": router.global_alt,
        "val_best": val_best,
        "metrics": rows,
        "subgroups": subgroups,
        "gap": gap,
        "opportunity": decomp,
        "certification": cert_srr.to_dict(),  # CRR-Boot (deploy gate)
        "certification_formal": cert_formal.to_dict(),  # CRR-Formal (FS report only)
        "certification_paired": paired,
        "certification_soft": soft_cert,  # pre-fixed soft audits (report-only)
        "certification_fallback": None if cert_fallback is None else cert_fallback.to_dict(),
        "crr_deployed": crr["deployed"],
        "crr_certified": bool(crr["certified"]),
        "crr_gate": "CRR-Boot",
        "B_cert": float(crr["B_cert"]) if crr["B_cert"] == crr["B_cert"] else float("nan"),
        "B_cert_formal": float(cert_formal.B_cert),
        "B_boot_empirical": float(crr["B_cert"]) if crr["B_cert"] == crr["B_cert"] else 0.0,
        "B_formal_certified": float(cert_formal.B_cert),
        "U_boot": float(cert_srr.U),
        "U_formal": float(cert_formal.U),
        "d_diagnostics": cert_srr.diagnostics,
        "clipping_sensitivity": clip_sens,
        "switch_rate_srr": srr_te["switch_rate"],
        "switch_rate_crr": float(srr_te["switch_rate"] if crr["deployed"] == "candidate" else 0.0),
        "mean_estimated_gain_switched": float(srr_te["estimated_gain"][srr_te["switched"]].mean())
        if srr_te["switched"].any()
        else 0.0,
        "policy_gap_srr_minus_ric": float(l_srr - l_ric),
        "policy_gap_crr_minus_ric": float(l_crr - l_ric),
        "est_gap_ric_minus_ric_star": float(l_ric - l_ric_star) if l_ric_star == l_ric_star else float("nan"),
        "o3_gap_closed_srr": _closed("srr"),
        "o3_gap_closed_crr": _closed("crr"),
        "ric_star_gap_closed_srr": gap_closed_learnable(l_ref, l_srr, l_ric_star)
        if l_ric_star == l_ric_star
        else float("nan"),
        "audit_arrays": {
            "test": {
                "y": y_te,
                "p_ref": probs_te_p[ref],
                "p_srr": srr_te["p"],
                "p_crr": crr["p"],
                **{
                    f"p_{name}": ens_te[name]
                    for name in ("stacking", "weighted_ensemble", "moe_gate")
                    if name in ens_te
                },
            },
            "cert": {
                "y": y_cert,
                "p_ref": probs_cert_p[ref],
                "p_srr": srr_cert["p"],
                **{
                    f"p_{name}": ens_cert[name]
                    for name in ("stacking", "weighted_ensemble", "moe_gate")
                    if name in ens_cert
                },
            },
        },
        "cert_d_soft": {
            name: (
                np.asarray(
                    -(
                        y_cert * np.log(np.clip(ens_cert[name], 1e-6, 1 - 1e-6))
                        + (1.0 - y_cert) * np.log(np.clip(1.0 - ens_cert[name], 1e-6, 1 - 1e-6))
                    )
                    + (
                        y_cert * np.log(np.clip(probs_cert_p[ref], 1e-6, 1 - 1e-6))
                        + (1.0 - y_cert) * np.log(np.clip(1.0 - probs_cert_p[ref], 1e-6, 1 - 1e-6))
                    ),
                    dtype=float,
                )
            ).tolist()
            for name in ("stacking", "weighted_ensemble", "moe_gate")
            if name in ens_cert
        },
        "ric_star_gap_closed_crr": gap_closed_learnable(l_ref, l_crr, l_ric_star)
        if l_ric_star == l_ric_star
        else float("nan"),
        "hindsight_gap_closed_srr": gap_closed(l_ref, l_srr, l_h),
        "hindsight_gap_closed_crr": gap_closed(l_ref, l_crr, l_h),
        "o3_gap_closed_uncertainty": _closed("uncertainty_gate"),
        "o3_gap_closed_random": _closed("random_switch"),
        "o3_gap_closed_val_best": _closed("val_best"),
        "o3_gap_closed_stacking": _closed("stacking") if "stacking" in rows else float("nan"),
        "o3_gap_closed_weighted": _closed("weighted_ensemble") if "weighted_ensemble" in rows else float("nan"),
        "o3_gap_closed_moe": _closed("moe_gate") if "moe_gate" in rows else float("nan"),
        "bootstrap_ref_minus_srr_nll": boot,
        "bootstrap_srr_minus_ref_nll": bootstrap_vs_ref.get("srr"),
        "bootstrap_crr_minus_ref_nll": bootstrap_vs_ref.get("crr"),
        "bootstrap_vs_ref": bootstrap_vs_ref,
        "bootstrap_valbest_minus_srr_nll": boot_vs_valbest,
        "bootstrap_stacking_minus_srr_nll": boot_vs_stack,
        "o3_pick_freq": oracle_te["O3_pick_freq"],
        "ensemble_weights": ens.weights,
        "ensemble_weights_exp": ens.weights_exp,
        "ensemble_weight_diagnostics": ens.weight_diagnostics,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_cal)),
        "n_cal": int(len(y_cal)),
        "n_cert": int(len(y_cert)),
        "n_test": int(len(y_te)),
        "certification_split": "cert",
        "n_features": int(len(feats)),
        "n_img_features": int(len(cohort.img_cols)),
        "n_ehr_features": int(len(cohort.ehr_cols)),
        "cert_d": cert_d.tolist(),
        "cert_d_brier": cert_d_brier.tolist(),
        "cert_patient_ids": pids_cert.tolist(),
        "n_cert_events": int(np.sum(y_cert >= 0.5)),
        "test_y": y_te.tolist(),
        "test_p_ref": probs_te_p[ref].tolist(),
        "test_p_srr": srr_te["p"].tolist(),
        "test_p_crr": crr["p"].tolist(),
    }


def _mean_metrics(runs: list[dict]) -> dict:
    keys = set()
    for r in runs:
        keys |= set(r["metrics"].keys())
    out = {}
    for k in keys:
        block = {}
        for m in ("nll", "brier", "auroc", "auprc", "ece"):
            vals = []
            for r in runs:
                if k in r["metrics"] and np.isfinite(r["metrics"][k].get(m, np.nan)):
                    vals.append(r["metrics"][k][m])
            block[m] = float(np.mean(vals)) if vals else float("nan")
            block[f"{m}_std"] = float(np.std(vals)) if vals else float("nan")
        out[k] = block
    return out


def _write_table(path: Path, title: str, summary: dict, pl: dict, leak_res: dict | None) -> None:
    ref = pl["ref_name"]
    opp = pl.get("opportunity", {})
    lines = [
        f"# {title} (ref={ref}, router={pl.get('router_kind','?')})",
        "",
        f"- patients: {summary['n_patients']}, rows: {summary['n_rows']}, event_rate: {summary['event_rate']:.3f}",
        f"- features: ehr={pl.get('n_ehr_features','?')} img={pl.get('n_img_features','?')} total={pl.get('n_features','?')}",
        f"- split sizes: train={pl.get('n_train','?')} cal={pl.get('n_cal', pl.get('n_val','?'))} "
        f"cert={pl.get('n_cert','?')} test={pl.get('n_test','?')} "
        f"(certify on `{pl.get('certification_split','?')}` only)",
        f"- hindsight ΔNLL (ref−O3): {opp.get('delta_hindsight', float('nan')):.4f}",
        f"- Δ̂_pop (ref−widehat{{RIC}}*): {opp.get('delta_pop_hat', opp.get('delta_pop', float('nan'))):.4f}"
        f"  [certified Δ_pop={opp.get('delta_pop', float('nan'))}; "
        f"RIC*≼ref={opp.get('ric_star_dominates_ref', '?')}]",
        f"- Δ̂_fs (ref−RIC): {opp.get('delta_fs_hat', opp.get('delta_fs', float('nan'))):.4f}"
        f"  [certified Δ_fs={opp.get('delta_fs', float('nan'))}]",
        f"- estimation gap (RIC−widehat{{RIC}}*): {opp.get('delta_est', float('nan')):.4f}",
        f"- information gap (widehat{{RIC}}*−O3): {opp.get('delta_info', float('nan')):.4f}",
        f"- note: true Δ_pop≥0 (ref∈M); negative Δ̂_pop = proxy failure, not info-theoretic harm",
        f"- CRR certified: {pl.get('crr_certified')} deployed={pl.get('crr_deployed')} "
        f"B_cert={pl.get('B_cert', float('nan'))} "
        f"U={((pl.get('certification') or {}).get('U', float('nan')))}",
        f"- policy gap (SRR−RIC): {pl.get('policy_gap_srr_minus_ric', float('nan')):.4f}",
        f"- SRR switch rate (uncapped): {pl['switch_rate_srr']:.3f}",
        f"- CRR switch rate: {pl.get('switch_rate_crr', float('nan'))}",
        f"- RIC gap closed by CRR: {pl.get('o3_gap_closed_crr', pl.get('o3_gap_closed_srr'))}",
        f"- paired ΔNLL CRR−ref: "
        f"{(pl.get('bootstrap_crr_minus_ref_nll') or pl.get('bootstrap_srr_minus_ref_nll') or {'delta': float('nan')})['delta']:.4f} "
        f"CI {(pl.get('bootstrap_crr_minus_ref_nll') or pl.get('bootstrap_srr_minus_ref_nll') or {'ci95': (float('nan'), float('nan'))})['ci95']}",
        f"- paired ΔNLL SRR−ref (ablation): "
        f"{(pl.get('bootstrap_srr_minus_ref_nll') or {'delta': float('nan')})['delta']:.4f} "
        f"CI {(pl.get('bootstrap_srr_minus_ref_nll') or {'ci95': (float('nan'), float('nan'))})['ci95']}",
        "",
        "| Method | NLL | Brier | AUROC | ECE | RIC gap closed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    order = [
        ("lr", "LR + iso"),
        ("gbm", "GBM + iso"),
        ("mlp", "MLP + iso"),
        ("ref", f"Ref ({ref})"),
        ("val_best", f"Val-best ({pl.get('val_best','?')})"),
        ("stacking", "Stacking"),
        ("weighted_ensemble", "Weighted ensemble"),
        ("moe_gate", "MoE gate"),
        ("uncertainty_gate", "Uncertainty gate"),
        ("random_switch", "Random switch"),
        ("srr", "SRR uncapped (ablation)"),
        ("crr", "CRR (Boot pass)"),
        ("O_RIC", "O_RIC (finite-sample)"),
        ("O_RIC_star", "widehat{RIC}* (proxy)"),
        ("O3_hindsight", "O3 hindsight (label-aware)"),
    ]
    closed_map = {
        "srr": "o3_gap_closed_srr",
        "crr": "o3_gap_closed_crr",
        "uncertainty_gate": "o3_gap_closed_uncertainty",
        "random_switch": "o3_gap_closed_random",
        "val_best": "o3_gap_closed_val_best",
        "stacking": "o3_gap_closed_stacking",
        "weighted_ensemble": "o3_gap_closed_weighted",
        "moe_gate": "o3_gap_closed_moe",
        "ref": None,
        "O_RIC": None,
        "O_RIC_star": None,
        "O3_hindsight": None,
    }
    for key, label in order:
        if key not in pl["metrics"]:
            continue
        m = pl["metrics"][key]
        if key == "ref":
            closed = 0.0
        elif key == "O_RIC":
            closed = 1.0
        elif key in {"O_RIC_star", "O3_hindsight"}:
            closed = float("nan")
        else:
            ck = closed_map.get(key)
            closed = pl.get(ck, float("nan")) if ck else float("nan")
        closed_s = f"{closed:.3f}" if closed == closed else "—"
        nll_s = f"{m['nll']:.4f}"
        if "nll_std" in m and np.isfinite(m.get("nll_std", np.nan)):
            nll_s += f" ±{m['nll_std']:.3f}"
        lines.append(
            f"| {label} | {nll_s} | {m['brier']:.4f} | {m['auroc']:.3f} | {m['ece']:.3f} | {closed_s} |"
        )
    if leak_res is not None:
        lines += [
            "",
            "## Leakage negative control",
            f"- patient-level RIC gap closed: {pl['o3_gap_closed_srr']:.3f}",
            f"- admission-level RIC gap closed: {leak_res['o3_gap_closed_srr']:.3f}",
        ]
    lines += ["", "## Top systematic-error subgroups (Cal)"]
    for s in pl.get("subgroups", [])[:8]:
        lines.append(f"- `{s['name']}` mass={s['mass']:.3f} lift={s['lift']:.2f} n={s['n']}")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _conv(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {k: _conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_conv(v) for v in o]
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    out_dir = ROOT / cfg.get("output_dir", "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    cohort = load_cohort_from_config(cfg, ROOT)
    source = cfg.get("source", "synthetic")
    protocol = cfg.get("protocol", "holdout")

    if protocol == "kfold":
        n_splits = int(cfg.get("n_splits", 5))
        n_repeats = int(cfg.get("n_repeats", 1))
        fold_runs = []
        for r in range(n_repeats):
            folds = patient_stratified_kfold(
                cohort.frame, n_splits=n_splits, seed=int(cfg["seed"]) + 100 * r
            )
            for i, splits in enumerate(folds):
                assert_patient_level(cohort.frame, splits)
                fold_runs.append(run_once(splits, cohort, cfg, tag=f"kfold_r{r}_f{i}"))
        mean_rows = _mean_metrics(fold_runs)
        pl = dict(fold_runs[0])
        pl["metrics"] = {**pl["metrics"], **mean_rows}
        l_ref = mean_rows["ref"]["nll"]
        l_ric = mean_rows.get("O_RIC", mean_rows["ref"])["nll"]
        l_star = mean_rows.get("O_RIC_star", mean_rows.get("O_RIC", mean_rows["ref"]))["nll"]
        l_h = mean_rows.get("O3_hindsight", mean_rows.get("O3_best", mean_rows["ref"]))["nll"]
        d_pop_hat = l_ref - l_star
        d_fs_hat = l_ref - l_ric
        star_dom = l_star <= l_ref + 1e-12
        ric_dom = l_ric <= l_ref + 1e-12
        pl["opportunity"] = {
            "L_ref": l_ref,
            "L_RIC": l_ric,
            "L_RIC_star": l_star,
            "L_hindsight": l_h,
            "L_O3": l_h,
            "delta_hindsight": l_ref - l_h,
            "delta_pop_hat": d_pop_hat,
            "delta_fs_hat": d_fs_hat,
            "delta_pop": d_pop_hat if star_dom else float("nan"),
            "delta_fs": d_fs_hat if ric_dom else float("nan"),
            "delta_est": l_ric - l_star,
            "delta_info": l_star - l_h,
            "delta_learnable": d_fs_hat,
            "ric_star_dominates_ref": star_dom,
            "ric_dominates_ref": ric_dom,
            "population_ceiling_certified": star_dom,
            "note": (
                "True Δ_pop≥0 (ref∈M). Negative Δ̂_pop = proxy failure, "
                "not information-theoretic harm."
            ),
        }
        pl["gap"] = recoverable_gap(
            {
                "ref": mean_rows["ref"],
                "O3_hindsight": mean_rows.get("O3_hindsight", mean_rows["ref"]),
                "O_RIC": mean_rows.get("O_RIC", mean_rows["ref"]),
                "O_RIC_star": mean_rows.get("O_RIC_star", mean_rows.get("O_RIC", mean_rows["ref"])),
            },
            metric="nll",
        )
        for key, field in [
            ("srr", "o3_gap_closed_srr"),
            ("crr", "o3_gap_closed_crr"),
            ("uncertainty_gate", "o3_gap_closed_uncertainty"),
            ("random_switch", "o3_gap_closed_random"),
            ("val_best", "o3_gap_closed_val_best"),
            ("stacking", "o3_gap_closed_stacking"),
            ("weighted_ensemble", "o3_gap_closed_weighted"),
            ("moe_gate", "o3_gap_closed_moe"),
        ]:
            if key in mean_rows:
                pl[field] = gap_closed_learnable(l_ref, mean_rows[key]["nll"], l_ric)
        pl["switch_rate_srr"] = float(np.mean([r["switch_rate_srr"] for r in fold_runs]))
        pl["switch_rate_crr"] = float(np.mean([r.get("switch_rate_crr", 0.0) for r in fold_runs]))
        # Two-layer k-fold certification reporting (do not conflate):
        #   Layer A — per-fold CRR-Boot gate (list of fold decisions)
        #   Layer B — global majority deploy rule (separate decision)
        fold_cert = [bool(r.get("crr_certified")) for r in fold_runs]
        frac_cert = float(np.mean(fold_cert)) if fold_cert else 0.0
        Us = [r.get("certification", {}).get("U", np.nan) for r in fold_runs]
        Ds = [r.get("certification", {}).get("mean_D", np.nan) for r in fold_runs]
        B_folds = [r.get("B_cert", np.nan) for r in fold_runs]
        U_formal = [r.get("U_formal", (r.get("certification_formal") or {}).get("U", np.nan)) for r in fold_runs]
        B_formal = [r.get("B_cert_formal", (r.get("certification_formal") or {}).get("B_cert", np.nan)) for r in fold_runs]
        formal_cert = [
            bool((r.get("certification_formal") or {}).get("certified", False)) for r in fold_runs
        ]

        # Layer B: global deploy decision (majority of Boot fold gates)
        global_deploy = bool(frac_cert >= 0.5)
        pl["crr_certified"] = global_deploy
        pl["crr_deployed"] = "candidate" if global_deploy else "ref"
        pl["crr_gate"] = "CRR-Boot"
        if global_deploy:
            B_cert_vals = [b for c, b in zip(fold_cert, B_folds) if c and b == b]
            pl["B_cert"] = float(np.mean(B_cert_vals)) if B_cert_vals else 0.0
        else:
            pl["B_cert"] = 0.0

        per_fold = []
        for i, r in enumerate(fold_runs):
            per_fold.append(
                {
                    "fold": i,
                    "n_cert": r.get("n_cert"),
                    "boot_U": Us[i],
                    "boot_B_cert": B_folds[i],
                    "boot_certified": fold_cert[i],
                    "formal_U": U_formal[i],
                    "formal_B_cert": B_formal[i],
                    "formal_certified": formal_cert[i],
                    "mean_D": Ds[i],
                    "max_abs_d": (r.get("d_diagnostics") or {}).get("max_abs"),
                }
            )

        pl["certification_per_fold"] = per_fold  # Layer A
        pl["certification_global"] = {  # Layer B
            "rule": "majority_CRR_Boot_folds",
            "frac_boot_certified": frac_cert,
            "n_folds": int(len(fold_runs)),
            "n_folds_boot_certified": int(sum(fold_cert)),
            "n_folds_formal_certified": int(sum(formal_cert)),
            "deploy": pl["crr_deployed"],
            "B_cert_deployed": pl["B_cert"],
            "note": (
                "Global deploy ≠ median(U). Per-fold Boot gates are Layer A; "
                "majority deploy is Layer B. Formal is reported, never the deploy gate."
            ),
        }
        pl["certification"] = {
            "U": float(np.nanmedian(Us)) if Us else float("nan"),
            "mean_U": float(np.nanmean(Us)) if Us else float("nan"),
            "median_U": float(np.nanmedian(Us)) if Us else float("nan"),
            "mean_D": float(np.nanmean(Ds)) if Ds else float("nan"),
            "B_cert": pl["B_cert"],
            "certified": global_deploy,
            "frac_certified": frac_cert,
            "n_folds": int(len(fold_runs)),
            "n_folds_certified": int(sum(fold_cert)),
            "gate_name": "CRR-Boot",
            "note": (
                "Summary only: U=median fold Boot-U; certified=Layer-B majority; "
                "see certification_per_fold / certification_global."
            ),
        }
        pl["certification_formal"] = {
            "median_U": float(np.nanmedian(U_formal)) if U_formal else float("nan"),
            "mean_U": float(np.nanmean(U_formal)) if U_formal else float("nan"),
            "frac_certified": float(np.mean(formal_cert)) if formal_cert else 0.0,
            "gate_name": "CRR-Formal",
            "note": "Finite-sample Hoeffding report only; not used for deploy.",
        }
        pl["U_boot"] = pl["certification"]["median_U"]
        pl["U_formal"] = pl["certification_formal"]["median_U"]
        # Aggregate pre-fixed soft Cert audits (median fold U; report-only).
        soft_names = ("stacking", "weighted_ensemble", "moe_gate")
        soft_agg: dict = {}
        for sname in soft_names:
            Us_s = [
                (r.get("certification_soft") or {}).get(sname, {}).get("U", np.nan)
                for r in fold_runs
            ]
            Ds_s = [
                (r.get("certification_soft") or {}).get(sname, {}).get("mean_D", np.nan)
                for r in fold_runs
            ]
            if not any(u == u for u in Us_s):
                continue
            med_U = float(np.nanmedian(Us_s))
            soft_agg[sname] = {
                "U": med_U,
                "mean_D": float(np.nanmean(Ds_s)) if any(d == d for d in Ds_s) else float("nan"),
                "median_U": med_U,
                "n_folds": int(len(fold_runs)),
                "n_folds_pass_gamma0": int(sum(1 for u in Us_s if u == u and u < 0.0)),
                "n_folds_pass_primary": int(
                    sum(1 for u in Us_s if u == u and u < -0.01)
                ),
                "action_gamma0": "combine" if med_U < 0.0 else "keep",
                "action_primary": "combine" if med_U < -0.01 else "keep",
                "note": (
                    "I-SPY soft audit: median fold Boot-U; not a multi-arm "
                    "selection rule; report-only."
                ),
            }
        pl["certification_soft"] = soft_agg
        # Empirical Boot budget vs finite-sample Formal budget (do not conflate).
        pl["B_cert"] = float(pl["B_cert"])  # Layer-B Boot deploy budget (empirical)
        formal_B_folds = [
            float(max(0.0, -u)) if u == u else 0.0 for u in U_formal
        ]
        # True certified Formal budget: 0 unless Formal gate passes (almost never clinically).
        pl["B_cert_formal"] = (
            float(np.mean([b for c, b in zip(formal_cert, formal_B_folds) if c]))
            if any(formal_cert)
            else 0.0
        )
        pl["B_boot_empirical"] = pl["B_cert"]
        pl["B_formal_certified"] = pl["B_cert_formal"]

        # Aggregate ε-clipping sensitivity across folds.
        # Use *median* fold-level U_Boot / U_Formal so Table~\ref{tab:clipping_sens}
        # matches Tables~\ref{tab:clinical_cert}--\ref{tab:d_diagnostics}
        # (which report pl["U_boot"]=median, pl["U_formal"]=median).
        # mean_D stays the mean of fold-level Cert mean_D (same as those tables' \(\bar D\)).
        clip_rows: dict[float, list[dict]] = {}
        for r in fold_runs:
            for row in r.get("clipping_sensitivity") or []:
                clip_rows.setdefault(float(row["eps"]), []).append(row)
        agg_clip = []
        for eps in sorted(clip_rows):
            rows = clip_rows[eps]

            def _mean(key):
                vals = [x.get(key) for x in rows if x.get(key) == x.get(key)]
                return float(np.mean(vals)) if vals else float("nan")

            def _median(key):
                vals = [x.get(key) for x in rows if x.get(key) == x.get(key)]
                return float(np.median(vals)) if vals else float("nan")

            agg_clip.append(
                {
                    "eps": eps,
                    "B_clip": _median("B_clip"),
                    "mean_D": _mean("mean_D"),
                    "mean_D_median": _median("mean_D"),
                    "max_abs_d": float(np.nanmax([x.get("max_abs_d", np.nan) for x in rows])),
                    "U_boot": _median("U_boot"),
                    "U_boot_mean": _mean("U_boot"),
                    "B_boot": _median("B_boot"),
                    "boot_certified_frac": float(
                        np.mean([1.0 if x.get("boot_certified") else 0.0 for x in rows])
                    ),
                    "U_formal": _median("U_formal"),
                    "U_formal_mean": _mean("U_formal"),
                    "B_formal": _median("B_formal"),
                    "formal_certified_frac": float(
                        np.mean([1.0 if x.get("formal_certified") else 0.0 for x in rows])
                    ),
                    "note": (
                        "I-SPY/k-fold: median of fold-level U_Boot(ε)/U_Formal(ε) "
                        "(matches clinical_cert / d_diagnostics); "
                        "mean_D = mean of fold Cert mean_D; "
                        "U_*_mean retained for diagnostics only."
                    ),
                }
            )
        pl["clipping_sensitivity"] = agg_clip

        # Layer-A vs Layer-B Test metrics (do not conflate):
        #   crr          = fold-wise CRR (each fold uses its own Boot gate)
        #   crr_global   = single Layer-B decision applied to every fold
        #                  (SRR if majority deploy, else ref)
        pl["metrics"]["crr_foldwise"] = mean_rows.get("crr", mean_rows["ref"])
        if global_deploy:
            pl["metrics"]["crr_global"] = mean_rows.get("srr", mean_rows["ref"])
        else:
            pl["metrics"]["crr_global"] = mean_rows["ref"]
        # Keep `crr` = fold-wise for backward compatibility with older tables.
        pl["metrics"]["crr"] = pl["metrics"]["crr_foldwise"]

        # Replace fold-0 leftover diagnostics with an across-fold aggregate.
        # (Previously pl=dict(fold_runs[0]) left fold-0 d_diagnostics in place.)
        max_abs_vals = [
            (r.get("d_diagnostics") or {}).get("max_abs", np.nan) for r in fold_runs
        ]
        n_certs = [r.get("n_cert", np.nan) for r in fold_runs]
        radii = [
            (r.get("d_diagnostics") or {}).get("hoeffding_radius", np.nan) for r in fold_runs
        ]
        pl["d_diagnostics"] = {
            "n": int(np.nanmedian(n_certs)) if n_certs else None,
            "n_definition": "per-fold Cert size (median across folds; not pooled)",
            "mean": float(np.nanmean(Ds)) if Ds else float("nan"),
            "mean_definition": "mean of fold-level Cert mean_D (not patient-pooled)",
            "max_abs": float(np.nanmax(max_abs_vals)) if max_abs_vals else float("nan"),
            "max_abs_definition": "max over folds of fold-level max|d_i|",
            "hoeffding_radius": float(np.nanmedian(radii)) if radii else float("nan"),
            "note": (
                "I-SPY/k-fold: diagnostics are across-fold aggregates. "
                "Do not treat mean/n as a single Cert sample."
            ),
        }
        pl["certification"]["mean_D_definition"] = (
            "mean of fold-level Cert mean_D (not patient-pooled; not a single fold)"
        )
        pl["n_cert"] = pl["d_diagnostics"]["n"]
        pl["n_cert_definition"] = pl["d_diagnostics"]["n_definition"]

        # Average fold-level paired ΔNLL CIs (approximate for kfold reporting).
        boot_keys = set()
        for r in fold_runs:
            boot_keys |= set((r.get("bootstrap_vs_ref") or {}).keys())
        boot_avg = {}
        for name in sorted(boot_keys):
            deltas, los, his = [], [], []
            for r in fold_runs:
                b = (r.get("bootstrap_vs_ref") or {}).get(name)
                if not b:
                    continue
                deltas.append(b["delta"])
                los.append(b["ci95"][0])
                his.append(b["ci95"][1])
            if not deltas:
                continue
            boot_avg[name] = {
                "delta": float(np.mean(deltas)),
                "ci95": (float(np.mean(los)), float(np.mean(his))),
                "delta_std": float(np.std(deltas)),
                "metric": "nll",
                "n_boot": "mean_over_folds",
                "note": "kfold: mean of fold-level patient-block bootstrap CIs",
            }
        # Explicit Layer-A / Layer-B Δ rows
        if "crr" in boot_avg:
            boot_avg["crr_foldwise"] = {
                **boot_avg["crr"],
                "note": "Layer A: mean of fold-wise CRR−ref ΔNLL CIs",
            }
        if global_deploy and "srr" in boot_avg:
            boot_avg["crr_global"] = {
                **boot_avg["srr"],
                "note": "Layer B majority deploy=candidate: same as uncapped SRR−ref",
            }
        else:
            boot_avg["crr_global"] = {
                "delta": 0.0,
                "ci95": (0.0, 0.0),
                "delta_std": 0.0,
                "metric": "nll",
                "n_boot": "layer_b_refuse",
                "note": "Layer B majority deploy=ref ⇒ ΔNLL=0 by construction",
            }
        pl["bootstrap_vs_ref"] = boot_avg
        if "srr" in boot_avg:
            pl["bootstrap_srr_minus_ref_nll"] = boot_avg["srr"]
            pl["bootstrap_ref_minus_srr_nll"] = {
                "delta": -boot_avg["srr"]["delta"],
                "ci95": (-boot_avg["srr"]["ci95"][1], -boot_avg["srr"]["ci95"][0]),
                "metric": "nll",
                "n_boot": "mean_over_folds",
            }
        if "crr" in boot_avg:
            pl["bootstrap_crr_minus_ref_nll"] = boot_avg["crr"]
        pl["bootstrap_crr_foldwise_minus_ref_nll"] = boot_avg.get("crr_foldwise")
        pl["bootstrap_crr_global_minus_ref_nll"] = boot_avg.get("crr_global")
        summary = {
            "source": source,
            "protocol": "kfold",
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "patient_level": pl,
            "folds": fold_runs,
            "n_rows": int(len(cohort.frame)),
            "n_patients": int(cohort.frame["patient_id"].nunique()),
            "event_rate": float(cohort.frame["y"].mean()),
            "role": cfg.get("role", "primary"),
        }
        leak_res = None
    else:
        splits = patient_level_split(
            cohort.frame,
            seed=cfg["seed"],
            ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
        )
        assert_patient_level(cohort.frame, splits)
        patient_res = run_once(splits, cohort, cfg, tag="patient_level")
        leak_res = None
        if cfg.get("leakage_control", source == "synthetic"):
            leaky = admission_level_split(
                cohort.frame,
                seed=cfg["seed"],
                ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
            )
            leak_res = run_once(leaky, cohort, cfg, tag="admission_level_leaky")
        summary = {
            "source": source,
            "protocol": "holdout",
            "patient_level": patient_res,
            "admission_level_leaky": leak_res,
            "n_rows": int(len(cohort.frame)),
            "n_patients": int(cohort.frame["patient_id"].nunique()),
            "event_rate": float(cohort.frame["y"].mean()),
            "role": cfg.get("role", "primary"),
        }
        pl = patient_res

    (out_dir / "summary.json").write_text(json.dumps(_conv(summary), indent=2))
    _write_table(out_dir / "results_table.md", f"CRR {source} results", summary, pl, leak_res)
    order = [
        ("lr", "LR + iso"),
        ("gbm", "GBM + iso"),
        ("mlp", "MLP + iso"),
        ("ref", f"Ref ({pl['ref_name']})"),
        ("val_best", f"Val-best ({pl.get('val_best','?')})"),
        ("stacking", "Stacking"),
        ("weighted_ensemble", "Weighted ensemble"),
        ("moe_gate", "MoE gate"),
        ("srr", "SRR uncapped"),
        ("crr", "CRR"),
        ("O_RIC", "O_RIC"),
        ("O_RIC_star", "O_RIC*"),
        ("O3_hindsight", "O3 hindsight"),
    ]
    rows = []
    for k, lab in order:
        if k in pl["metrics"]:
            rows.append({"method": lab, **pl["metrics"][k]})
    pd.DataFrame(rows).to_csv(out_dir / "metrics.csv", index=False)
    print(f"\nWrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
