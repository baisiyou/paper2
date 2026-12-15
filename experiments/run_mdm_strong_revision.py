#!/usr/bin/env python3
"""MDM strong-revision analyses: Platt/ε, Brier co-primary, positive control, NPI incumbent.

Writes locked JSON under outputs/mdm_strong/ and TeX tables under paper/tables/.
Does not overwrite canonical METABRIC isotonic summaries.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import PRIMARY, run_once  # noqa: E402
from srr.baselines import (  # noqa: E402
    calibrate_predictions,
    fit_baselines,
    predict_proba_bundle,
)
from srr.certify import (  # noqa: E402
    certify_from_differences,
    difference_brier_bound,
    difference_loss_bound,
)
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.eom import build_eom_features, case_losses  # noqa: E402
from srr.metrics import brier, ece, nll, summarize  # noqa: E402
from srr.oof import build_calibrated_oof_features  # noqa: E402
from srr.reference import select_reference  # noqa: E402
from srr.router import apply_router, fit_router  # noqa: E402

GAMMA = 0.01
PAPER = ROOT / "paper" / "tables"
OUT = ROOT / "outputs" / "mdm_strong"


def _boot(d: np.ndarray, *, bound: float, gamma: float, seed: int = 7, n_boot: int = 1000):
    return certify_from_differences(
        np.asarray(d, float),
        alpha=0.05,
        n_boot=n_boot,
        seed=seed,
        method="bootstrap",
        bound=bound,
        margin_gamma=gamma,
    )


def _slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    logit = np.log(p / (1 - p))
    lr = LogisticRegression(max_iter=2000, random_state=7)
    lr.fit(logit.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _action(u: float, gamma: float = GAMMA) -> str:
    return "authorize" if u < -gamma else "refuse"


def _row_from_pl(pl: dict, *, tag: str) -> dict:
    m = pl["metrics"]
    cert = pl["certification"]
    u = float(pl.get("U_boot", cert["U"]))
    d = np.asarray(pl["cert_d"], float)
    d_b = np.asarray(pl.get("cert_d_brier", []), float)
    y_te = np.asarray(pl["test_y"], float)
    p_te = np.asarray(pl["test_p_ref"], float)
    slope, intercept = _slope_intercept(y_te, p_te)
    event_rate = float(np.mean(y_te))
    null_nll = float(
        -(event_rate * math.log(event_rate) + (1 - event_rate) * math.log(1 - event_rate))
        if 0 < event_rate < 1
        else float("nan")
    )
    out = {
        "tag": tag,
        "ref_name": pl["ref_name"],
        "n_cert": int(pl["n_cert"]),
        "L_ref": float(m["ref"]["nll"]),
        "L_srr": float(m["srr"]["nll"]),
        "AUROC": float(m["ref"]["auroc"]),
        "ECE": float(m["ref"].get("ece", float("nan"))),
        "slope": slope,
        "intercept": intercept,
        "null_nll": null_nll,
        "mean_d_nll": float(np.mean(d)),
        "median_d_nll": float(np.median(d)),
        "frac_router_better_nll": float(np.mean(d < 0)),
        "max_abs_d_nll": float(np.max(np.abs(d))),
        "U_boot_nll": u,
        "action_nll": _action(u),
    }
    if len(d_b) == len(d):
        cb = _boot(d_b, bound=difference_brier_bound(), gamma=GAMMA, seed=7)
        out.update(
            {
                "mean_d_brier": float(np.mean(d_b)),
                "median_d_brier": float(np.median(d_b)),
                "frac_router_better_brier": float(np.mean(d_b < 0)),
                "max_abs_d_brier": float(np.max(np.abs(d_b))),
                "U_boot_brier": float(cb.U),
                "action_brier": _action(float(cb.U)),
            }
        )
    return out


def _calibrate_slope_bundle(bundle, X_cal, y_cal):
    """Logistic (Platt-on-logit / slope) recalibration of frozen base probs."""
    raw = predict_proba_bundle(bundle, X_cal, calibrated=False)
    calibrated = {}
    for name, p in raw.items():
        p = np.clip(p, 1e-6, 1 - 1e-6)
        logit = np.log(p / (1 - p)).reshape(-1, 1)
        lr = LogisticRegression(max_iter=2000, random_state=7)
        lr.fit(logit, y_cal)

        class _SlopeCal:
            def __init__(self, base, cal):
                self.base = base
                self.cal = cal

            def predict_proba(self, X):
                pb = self.base.predict_proba(X)[:, 1]
                pb = np.clip(pb, 1e-6, 1 - 1e-6)
                z = np.log(pb / (1 - pb)).reshape(-1, 1)
                pr = self.cal.predict_proba(z)[:, 1]
                return np.column_stack([1 - pr, pr])

        calibrated[name] = _SlopeCal(bundle.models[name], lr)
    bundle.calibrated = calibrated
    probs = predict_proba_bundle(bundle, X_cal, calibrated=True)
    best_name, best_nll = "gbm", np.inf
    for name in ("lr", "gbm", "mlp"):
        nn = nll(y_cal, probs[name])
        if nn < best_nll:
            best_nll, best_name = nn, name
    bundle.ref_name = best_name
    return bundle


def run_calibration_variants() -> list[dict]:
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    splits = patient_level_split(
        cohort.frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    assert_patient_level(cohort.frame, splits)
    rows = []
    for method in ("isotonic", "sigmoid"):
        c = dict(cfg)
        c["calibration"] = method
        c["output_dir"] = f"outputs/mdm_strong/metabric_{method}"
        pl = run_once(splits, cohort, c, tag=f"MET_{method}")
        # persist slim summary for reuse
        dest = OUT / f"metabric_{method}"
        dest.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in pl.items() if k != "audit_arrays"}
        # keep arrays needed downstream as lists
        for key in ("cert_d", "cert_d_brier", "test_y", "test_p_ref"):
            if key in pl:
                slim[key] = np.asarray(pl[key]).tolist()
        # run_once stores some under nested; normalize
        if "cert_d" not in slim and "audit_arrays" in pl:
            aa = pl["audit_arrays"]["cert"]
            slim["cert_d"] = (
                case_losses(aa["y"], aa["p_srr"]) - case_losses(aa["y"], aa["p_ref"])
            ).tolist()
            slim["cert_d_brier"] = (
                case_losses(aa["y"], aa["p_srr"], kind="brier")
                - case_losses(aa["y"], aa["p_ref"], kind="brier")
            ).tolist()
            slim["test_y"] = pl["audit_arrays"]["test"]["y"].tolist()
            slim["test_p_ref"] = pl["audit_arrays"]["test"]["p_ref"].tolist()
            slim["n_cert"] = int(len(slim["cert_d"]))
        (dest / "summary.json").write_text(json.dumps({"patient_level": slim}, indent=2, default=str))
        rows.append(_row_from_pl(slim if "metrics" in slim else pl, tag=f"cal:{method}"))

    # Slope / logistic-on-logit recalibration (custom path through run_once pieces)
    # Reuse isotonic run's trained models is hard; refit with slope calibrator via monkeypatch.
    from run_pipeline import _slice  # local

    X_tr, y_tr = _slice(cohort.frame, splits["train"], cohort.feature_cols)
    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    X_cal, y_cal = _slice(cohort.frame, splits["cal"], cohort.feature_cols)
    bundle = _calibrate_slope_bundle(bundle, X_cal, y_cal)
    # Force cfg calibration unused; run_once always recalibrates — so build a minimal cert here.
    c = dict(cfg)
    c["calibration"] = "isotonic"  # will be overwritten below by injecting
    # Use a light custom audit: specialists + router against slope-calibrated probs
    pl_slope = _custom_audit_with_bundle(cohort, splits, c, bundle, tag="MET_slope")
    dest = OUT / "metabric_slope"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps({"patient_level": pl_slope}, indent=2, default=str))
    rows.append(_row_from_pl(pl_slope, tag="cal:slope"))
    return rows


def _custom_audit_with_bundle(cohort, splits, cfg, bundle, *, tag: str, extra_probs_builder=None) -> dict:
    """Router audit given a calibrated BaselineBundle (and optional extra ref)."""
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
    pids_tr = frame.loc[splits["train"], "patient_id"].to_numpy()

    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_tr = predict_proba_bundle(bundle, X_tr, calibrated=True)
    probs_cert = predict_proba_bundle(bundle, X_cert, calibrated=True)
    probs_te = predict_proba_bundle(bundle, X_te, calibrated=True)

    if extra_probs_builder is not None:
        extra = extra_probs_builder(frame, splits)
        for split_name, probs in (
            ("cal", probs_cal),
            ("train", probs_tr),
            ("cert", probs_cert),
            ("test", probs_te),
        ):
            probs[extra["name"]] = extra[split_name]
        ref = extra["name"]
        ref_rule = extra.get("rule", f"forced:{ref}")
    else:
        ref, ref_rule = select_reference(probs_cal, y_cal, configured=None)

    # OOF features require a model present in the bundle; use GBM scaffold then swap ref.
    oof_ref = ref if ref in bundle.models else "gbm"
    rcfg = cfg["router"]
    probs_oof, eom_oof = build_calibrated_oof_features(
        frame.loc[splits["train"]],
        X_tr,
        y_tr,
        pids_tr,
        bundle,
        oof_ref,
        seed=cfg["seed"],
        n_splits=int(rcfg.get("n_oof_splits", 5)),
    )
    if extra_probs_builder is not None:
        probs_oof = dict(probs_oof)
        probs_oof[ref] = extra["train"]
    eom_tr = build_eom_features(frame.loc[splits["train"]], probs_tr, ref)
    eom_cal = build_eom_features(frame.loc[splits["cal"]], probs_cal, ref)
    eom_cert = build_eom_features(frame.loc[splits["cert"]], probs_cert, ref)
    eom_te = build_eom_features(frame.loc[splits["test"]], probs_te, ref)
    eom_oof = build_eom_features(frame.loc[splits["train"]], probs_oof, ref)
    entropy_thr = float(np.quantile(eom_cal["u_entropy"].to_numpy(), float(rcfg.get("max_entropy_q", 0.90))))
    from srr.eom import screen_subgroups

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
        delta=float(rcfg.get("switch_delta", 0.01)),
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
    srr_te = apply_router(router, probs_te, eom_te, sub_names)
    d = case_losses(y_cert, srr_cert["p"]) - case_losses(y_cert, probs_cert[ref])
    d_b = case_losses(y_cert, srr_cert["p"], kind="brier") - case_losses(
        y_cert, probs_cert[ref], kind="brier"
    )
    cert = _boot(d, bound=difference_loss_bound(1e-6), gamma=GAMMA, seed=7)
    u = float(cert.U)
    refuse = u >= -GAMMA
    p_deploy = probs_te[ref] if refuse else srr_te["p"]
    return {
        "tag": tag,
        "ref_name": ref,
        "ref_rule": ref_rule,
        "n_cert": int(len(y_cert)),
        "n_test": int(len(y_te)),
        "U_boot": u,
        "crr_certified": bool(cert.certified),
        "certification": {"U": u, "mean_D": float(np.mean(d)), "certified": bool(cert.certified)},
        "cert_d": d.tolist(),
        "cert_d_brier": d_b.tolist(),
        "test_y": y_te.tolist(),
        "test_p_ref": probs_te[ref].tolist(),
        "metrics": {
            "ref": summarize(y_te, probs_te[ref]),
            "srr": summarize(y_te, srr_te["p"]),
            "crr": summarize(y_te, p_deploy),
        },
        "switch_rate_srr": float(srr_te["switch_rate"]),
    }


def _npi_builder(frame, splits):
    X = frame[["NPI"]].to_numpy(dtype=float)
    y = frame["y"].to_numpy(dtype=float)
    tr, cal = splits["train"], splits["cal"]
    lr = LogisticRegression(max_iter=1000, random_state=7)
    lr.fit(X[tr], y[tr])
    p_cal_raw = lr.predict_proba(X[cal])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_cal_raw, y[cal])

    def _cal(idx):
        return np.asarray(iso.predict(lr.predict_proba(X[idx])[:, 1]), float)

    return {
        "name": "npi",
        "rule": "npi_logistic_isotonic_cal",
        "train": _cal(splits["train"]),
        "cal": _cal(cal),
        "cert": _cal(splits["cert"]),
        "test": _cal(splits["test"]),
    }


def run_npi_incumbent() -> dict:
    cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    cohort = load_cohort_from_config(cfg, ROOT)
    splits = patient_level_split(
        cohort.frame, seed=int(cfg["seed"]), ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))
    )
    assert_patient_level(cohort.frame, splits)
    from run_pipeline import _slice

    X_tr, y_tr = _slice(cohort.frame, splits["train"], cohort.feature_cols)
    X_cal, y_cal = _slice(cohort.frame, splits["cal"], cohort.feature_cols)
    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method="isotonic")
    pl = _custom_audit_with_bundle(
        cohort, splits, cfg, bundle, tag="MET_npi_incumbent", extra_probs_builder=_npi_builder
    )
    dest = OUT / "metabric_npi_incumbent"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps({"patient_level": pl}, indent=2, default=str))
    return _row_from_pl(pl, tag="incumbent:npi")


def run_eps_and_brier_locked() -> dict:
    pl = json.loads((ROOT / "outputs/metabric/summary.json").read_text())["patient_level"]
    y = None
    # Reconstruct ε sensitivity from locked cert probs if present via clipping_sensitivity
    clip = pl.get("clipping_sensitivity") or []
    d_nll = np.asarray(pl["cert_d"], float)
    d_b = np.asarray(pl["cert_d_brier"], float)
    eps_rows = []
    for row in clip:
        eps_rows.append(
            {
                "eps": row["eps"],
                "mean_D": row["mean_D"],
                "max_abs_d": row.get("max_abs_d"),
                "U_boot": row["U_boot"],
                "boot_pass": bool(row.get("boot_certified", False)),
                "action": _action(float(row["U_boot"])),
            }
        )
    # Also recompute Brier / NLL co-primary at γ=0.01 with fixed seed
    cn = _boot(d_nll, bound=difference_loss_bound(1e-6), gamma=GAMMA, seed=7)
    cb = _boot(d_b, bound=difference_brier_bound(), gamma=GAMMA, seed=7)
    # drop top-1 for brier as well
    order = np.argsort(d_nll)
    d_nll_drop = np.delete(d_nll, order[0])
    order_b = np.argsort(d_b)
    d_b_drop = np.delete(d_b, order_b[0])
    cn1 = _boot(d_nll_drop, bound=difference_loss_bound(1e-6), gamma=GAMMA, seed=7)
    cb1 = _boot(d_b_drop, bound=difference_brier_bound(), gamma=GAMMA, seed=7)
    return {
        "eps_rows": eps_rows,
        "co_primary": {
            "nll": {
                "mean": float(d_nll.mean()),
                "median": float(np.median(d_nll)),
                "frac_neg": float(np.mean(d_nll < 0)),
                "max_abs": float(np.max(np.abs(d_nll))),
                "U": float(cn.U),
                "action": _action(float(cn.U)),
            },
            "brier": {
                "mean": float(d_b.mean()),
                "median": float(np.median(d_b)),
                "frac_neg": float(np.mean(d_b < 0)),
                "max_abs": float(np.max(np.abs(d_b))),
                "U": float(cb.U),
                "action": _action(float(cb.U)),
            },
            "nll_drop_top1": {
                "mean": float(d_nll_drop.mean()),
                "U": float(cn1.U),
                "action": _action(float(cn1.U)),
            },
            "brier_drop_top1": {
                "mean": float(d_b_drop.mean()),
                "U": float(cb1.U),
                "action": _action(float(cb1.U)),
            },
        },
    }


def run_positive_control() -> dict:
    """Positive controls where the gate should (and does) authorize replacement."""
    # 1) Matched phase simulator at clinical certificate size (from locked action_recovery)
    ar = json.loads((ROOT / "outputs/action_recovery/summary.json").read_text())
    op = ar["by_n_cert"]["327"]["operational"]
    # 2) Constructed light-tailed deployable regret with true μ=-0.05
    rng = np.random.default_rng(20261112)
    n = 327
    B = difference_brier_bound()
    d = np.clip(rng.normal(-0.05, 0.08, size=n), -B, B)
    cert = _boot(d, bound=B, gamma=GAMMA, seed=7)
    # 3) Same law, NLL-scale but bounded softly |d|<=2 to avoid clip extremes
    d2 = np.clip(rng.normal(-0.05, 0.12, size=n), -2.0, 2.0)
    cert2 = _boot(d2, bound=2.0, gamma=GAMMA, seed=7)
    # 4) Synthetic weak-lr cohort at γ=0.01 (may still refuse) + γ=0 sensitivity
    synth = json.loads((ROOT / "outputs/summary.json").read_text())["patient_level"]
    u_s = float(synth["U_boot"])
    return {
        "phase_sim_n327": {
            "route_recall_operational": op["recall"]["ROUTE"],
            "route_precision_operational": op["precision"]["ROUTE"],
            "operational_accuracy": op["accuracy"],
            "n_route_truth": op["support"]["ROUTE"],
            "n_route_recovered": op["confusion"]["ROUTE"]["ROUTE"],
        },
        "constructed_brier_mu_m0p05": {
            "n": n,
            "mean_d": float(d.mean()),
            "U_boot": float(cert.U),
            "action": _action(float(cert.U)),
            "note": "light-tailed Brier-scale paired regret; gate should authorize",
        },
        "constructed_bounded_nll_mu_m0p05": {
            "n": n,
            "mean_d": float(d2.mean()),
            "U_boot": float(cert2.U),
            "action": _action(float(cert2.U)),
            "bound": 2.0,
        },
        "synthetic_weak_lr": {
            "U_boot": u_s,
            "action_gamma_0p01": _action(u_s),
            "action_gamma_0": "authorize" if u_s < 0 else "refuse",
            "ref_name": synth.get("ref_name"),
            "L_ref": float(synth["metrics"]["ref"]["nll"]),
            "L_srr": float(synth["metrics"]["srr"]["nll"]),
        },
    }


def _tex_calib(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC calibration-method sensitivity (locked splits, seed~7). "
        r"Isotonic is the canonical pipeline; sigmoid $=$ Platt scaling; slope $=$ "
        r"logistic recalibration on $\mathrm{logit}(\hat p)$. Gate: bootstrap "
        r"$U_{\mathrm{Boot}}{<}{-}0.01$ on clipped-NLL paired regret.}",
        r"\label{tab:cal_method_sens}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Calibrator & $L_{\mathrm{ref}}$ & Slope & $\bar d$ & $\max|d|$ & "
        r"$P(d{<}0)$ & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
    ]
    labels = {"cal:isotonic": "isotonic", "cal:sigmoid": "Platt (sigmoid)", "cal:slope": "slope/logistic"}
    for r in rows:
        lab = labels.get(r["tag"], r["tag"])
        lines.append(
            f"{lab} & {r['L_ref']:.3f} & {r['slope']:.2f} & {r['mean_d_nll']:.3f} & "
            f"{r['max_abs_d_nll']:.1f} & {r['frac_router_better_nll']:.3f} & "
            f"{r['U_boot_nll']:.3f} & {r['action_nll']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_brier(co: dict, eps_rows: list[dict]) -> str:
    nll, br = co["nll"], co["brier"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Co-primary gates on locked METABRIC certificate paired regret "
        r"($\gamma{=}0.01$). Brier differences are bounded in $[-1,1]$ and are not "
        r"dominated by $\varepsilon$-clipping extremes. Drop-top-1 removes the most "
        r"router-favoring case under each loss.}",
        r"\label{tab:brier_coprimary}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Loss / subset & mean $d$ & median & $P(d{<}0)$ & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
        f"NLL (all) & {nll['mean']:.3f} & {nll['median']:.3f} & {nll['frac_neg']:.3f} & "
        f"{nll['U']:.3f} & {nll['action']} \\\\",
        f"NLL drop-top1 & {co['nll_drop_top1']['mean']:.3f} & --- & --- & "
        f"{co['nll_drop_top1']['U']:.3f} & {co['nll_drop_top1']['action']} \\\\",
        f"Brier (all) & {br['mean']:.3f} & {br['median']:.3f} & {br['frac_neg']:.3f} & "
        f"{br['U']:.3f} & {br['action']} \\\\",
        f"Brier drop-top1 & {co['brier_drop_top1']['mean']:.3f} & --- & --- & "
        f"{co['brier_drop_top1']['U']:.3f} & {co['brier_drop_top1']['action']} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC $\varepsilon$-clipping sensitivity of the NLL gate "
        r"($\gamma{=}0.01$). Primary protocol uses $\varepsilon{=}10^{-6}$.}",
        r"\label{tab:eps_gate_sens}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"$\varepsilon$ & mean $d$ & $\max|d|$ & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
    ]
    for r in eps_rows:
        mx = r["max_abs_d"]
        mx_s = f"{mx:.1f}" if mx == mx else "---"
        lines.append(
            f"{r['eps']:.0e} & {r['mean_D']:.3f} & {mx_s} & {r['U_boot']:.3f} & {r['action']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_pos(pos: dict) -> str:
    c1 = pos["constructed_brier_mu_m0p05"]
    c2 = pos["constructed_bounded_nll_mu_m0p05"]
    ph = pos["phase_sim_n327"]
    sy = pos["synthetic_weak_lr"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Positive-control settings in which the bootstrap gate "
        r"\emph{can} authorize replacement at $\gamma{=}0.01$. "
        r"Phase-simulator row: operational ROUTE recall at certificate $n{=}327$ "
        r"(Table~\ref{tab:action_recovery}). Constructed rows: light-tailed paired "
        r"regret with true mean $-0.05$. Synthetic weak-LR cohort is a mechanism "
        r"check (may still refuse at the primary margin).}",
        r"\label{tab:positive_control}",
        r"\begin{tabular}{lp{5.2cm}rr}",
        r"\toprule",
        r"Setting & Evidence & $U_{\mathrm{Boot}}$ / recall & Action \\",
        r"\midrule",
        "Phase sim (ROUTE truth) & Operational recovery at $n{=}327$ "
        f"({ph['n_route_recovered']}/{ph['n_route_truth']} seeds) & "
        f"{ph['route_recall_operational']:.2f} & authorize (when true) \\\\",
        r"Constructed Brier $\mu{=}{-}0.05$ & Light-tailed $d_i$, $n{=}327$, $B{=}1$ & "
        f"{c1['U_boot']:.3f} & {c1['action']} \\\\",
        r"Constructed bounded NLL $\mu{=}{-}0.05$ & $|d_i|{\le}2$, $n{=}327$ & "
        f"{c2['U_boot']:.3f} & {c2['action']} \\\\",
        f"Synthetic weak LR & Mechanism cohort; $L_{{\\mathrm{{ref}}}}{{=}}{sy['L_ref']:.3f}$ & "
        f"{sy['U_boot']:.3f} & {sy['action_gamma_0p01']} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _tex_npi(canonical: dict, npi: dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC with \textbf{NPI logistic as primary incumbent} "
        r"(isotonic-calibrated NPI-only logistic) versus the canonical GBM "
        r"incumbent. Specialists \{LR, GBM, MLP\} use the full clinical feature "
        r"stack; the router is refit to beat the stated incumbent. "
        r"Primary gate $\gamma{=}0.01$.}",
        r"\label{tab:npi_incumbent}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Incumbent & $L_{\mathrm{ref}}$ & $L_{\mathrm{SRR}}$ & Slope & "
        r"$\bar d$ & $U_{\mathrm{Boot}}$ & Action \\",
        r"\midrule",
        f"NPI logistic (primary) & {npi['L_ref']:.3f} & {npi['L_srr']:.3f} & "
        f"{npi['slope']:.2f} & {npi['mean_d_nll']:.3f} & {npi['U_boot_nll']:.3f} & "
        f"{npi['action_nll']} \\\\",
        f"GBM (canonical sensitivity) & {canonical['L_ref']:.3f} & {canonical['L_srr']:.3f} & "
        f"{canonical['slope']:.2f} & {canonical['mean_d_nll']:.3f} & "
        f"{canonical['U_boot_nll']:.3f} & {canonical['action_nll']} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)

    print("=== calibration variants ===")
    cal_rows = run_calibration_variants()
    print(json.dumps(cal_rows, indent=2, default=str))

    print("=== NPI as primary incumbent ===")
    npi_row = run_npi_incumbent()
    print(json.dumps(npi_row, indent=2, default=str))

    print("=== locked ε + Brier co-primary ===")
    locked = run_eps_and_brier_locked()
    # canonical row from isotonic cal_rows[0] if available
    canon = next(r for r in cal_rows if r["tag"] == "cal:isotonic")

    print("=== positive control ===")
    pos = run_positive_control()
    print(json.dumps(pos, indent=2, default=str))

    payload = {
        "calibration": cal_rows,
        "npi_incumbent": npi_row,
        "canonical_isotonic": canon,
        "locked_eps_brier": locked,
        "positive_control": pos,
        "gamma": GAMMA,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    (PAPER / "cal_method_sens.tex").write_text(_tex_calib(cal_rows))
    (PAPER / "brier_coprimary.tex").write_text(_tex_brier(locked["co_primary"], locked["eps_rows"]))
    (PAPER / "positive_control.tex").write_text(_tex_pos(pos))
    (PAPER / "npi_incumbent.tex").write_text(_tex_npi(canon, npi_row))
    # Keep legacy npi_ref_sens aligned with new primary framing
    (PAPER / "npi_ref_sens.tex").write_text(_tex_npi(canon, npi_row).replace("tab:npi_incumbent", "tab:npi_ref_sens"))

    print("Wrote", OUT / "summary.json")
    print("Wrote tables:", "cal_method_sens", "brier_coprimary", "positive_control", "npi_incumbent")


if __name__ == "__main__":
    main()
