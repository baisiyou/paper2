#!/usr/bin/env python3
"""IPCW-weighted survival sensitivity (evaluation only; models frozen).

Main clinical analysis uses horizon complete-case (drop censored-before-τ).
This script replays the same holdout fit, then reweights Test NLL/Brier by
IPCW weights w = 1/Ĝ(min(T,τ)), with Ĝ = KM censoring survival fit on
non-Test patients from the *raw* clinical table (includes early-censored).

Outputs:
  outputs/ipcw_sens/summary.json
  paper/tables/ipcw_sens.tex
"""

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
sys.path.insert(0, str(ROOT / "experiments"))

from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import patient_level_split  # noqa: E402
from srr.eom import build_eom_features, case_losses  # noqa: E402
from srr.ensembles import fit_ensembles, predict_ensembles  # noqa: E402
from srr.metrics import evaluate_probs  # noqa: E402
from srr.oof import build_calibrated_oof_features  # noqa: E402
from srr.reference import select_reference  # noqa: E402
from srr.router import apply_router, fit_router  # noqa: E402
from srr.survival import (  # noqa: E402
    binary_at_horizon,
    km_censoring_survival,
    parse_status,
    weighted_brier,
    weighted_nll,
)
from srr.certify import apply_certification, certify_recovery  # noqa: E402

PRIMARY = ("lr", "gbm", "mlp")

RAW_SPECS = {
    "metabric": {
        "raw": ROOT / "data/imaging/metabric/raw/data_clinical_patient.txt",
        "id_col": "PATIENT_ID",
        "time_col": "RFS_MONTHS",
        "event_col": "RFS_STATUS",
        "horizon": 60.0,
        "config": ROOT / "configs/metabric.yaml",
    },
    "tcga_brca": {
        "raw": ROOT / "data/imaging/tcga_brca/raw/data_clinical_patient.txt",
        "id_col": "PATIENT_ID",
        "time_col": None,  # prefer DFS then PFS
        "event_col": None,
        "horizon": 60.0,
        "config": ROOT / "configs/tcga.yaml",
    },
}


def _load_raw_survival(spec: dict) -> pd.DataFrame:
    raw = pd.read_csv(spec["raw"], sep="\t", comment="#")
    if spec["time_col"] is not None:
        time = pd.to_numeric(raw[spec["time_col"]], errors="coerce")
        event = parse_status(raw[spec["event_col"]])
    else:
        if raw["DFS_MONTHS"].notna().sum() > 200:
            time = pd.to_numeric(raw["DFS_MONTHS"], errors="coerce")
            event = parse_status(raw["DFS_STATUS"])
        else:
            time = pd.to_numeric(raw["PFS_MONTHS"], errors="coerce")
            event = parse_status(raw["PFS_STATUS"])
    out = pd.DataFrame(
        {
            "patient_id": raw[spec["id_col"]].astype(str),
            "time": time,
            "event": event,
        }
    )
    return out.loc[out["time"].notna() & out["event"].notna()].copy()


def _slice(frame, idx, cols):
    return frame.loc[idx, cols].to_numpy(), frame.loc[idx, "y"].to_numpy()


def fit_test_predictions(cfg: dict, cohort) -> dict:
    """Replay holdout pipeline; return Test labels/probs for key methods."""
    frame = cohort.frame
    feats = cohort.feature_cols
    splits = patient_level_split(
        frame,
        ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
        seed=cfg["seed"],
        patient_col="patient_id",
    )
    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_cal, y_cal = _slice(frame, splits["cal"], feats)
    X_cert, y_cert = _slice(frame, splits["cert"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)

    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])
    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_cal_p = {k: probs_cal[k] for k in PRIMARY}
    ref, _ = select_reference(probs_cal_p, y_cal, configured=cfg.get("ref_name"))
    bundle.ref_name = ref

    probs_tr = predict_proba_bundle(bundle, X_tr, calibrated=True)
    probs_cert = predict_proba_bundle(bundle, X_cert, calibrated=True)
    probs_te = predict_proba_bundle(bundle, X_te, calibrated=True)
    probs_tr_p = {k: probs_tr[k] for k in PRIMARY}
    probs_cert_p = {k: probs_cert[k] for k in PRIMARY}
    probs_te_p = {k: probs_te[k] for k in PRIMARY}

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
    from srr.eom import screen_subgroups

    sg_cfg = cfg["subgroup"]
    subgroups = screen_subgroups(
        eom_cal,
        loss_cal,
        alpha=sg_cfg["alpha"],
        beta=sg_cfg["beta"],
        opportunity=loss_cal - best_loss_cal,
        opportunity_alpha=sg_cfg.get("opportunity_alpha", 1.25),
        min_n=int(sg_cfg.get("min_n", 25)),
    )
    sub_names = [s["name"] for s in subgroups[:12]]

    ens = fit_ensembles(y_cal, probs_cal_p, eom_cal, seed=cfg["seed"], primary=PRIMARY)
    ens_te = predict_ensembles(ens, probs_te_p, eom_te)

    rcfg = cfg["router"]
    entropy_thr = float(
        np.quantile(eom_cal["u_entropy"].to_numpy(), float(rcfg.get("max_entropy_q", 0.90)))
    )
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
    srr_te = apply_router(router, probs_te_p, eom_te, sub_names)
    srr_cert = apply_router(router, probs_cert_p, eom_cert, sub_names)

    ccfg = cfg.get("certify") or {}
    cert_srr = certify_recovery(
        y_cert,
        srr_cert["p"],
        probs_cert_p[ref],
        patient_ids=frame.loc[splits["cert"], "patient_id"].to_numpy(),
        alpha=float(ccfg.get("alpha", 0.05)),
        n_boot=int(ccfg.get("n_boot", 1000)),
        seed=cfg["seed"] + 77,
        method="bootstrap",
        margin_gamma=float(ccfg.get("margin_gamma", 0.0)),
    )
    crr = apply_certification(
        cert_srr,
        srr_te["p"],
        probs_te_p[ref],
        p_fallback=None,
    )

    pids_te = frame.loc[splits["test"], "patient_id"].astype(str).to_numpy()
    return {
        "ref_name": ref,
        "splits": splits,
        "y_te": y_te,
        "pids_te": pids_te,
        "p": {
            "ref": probs_te_p[ref],
            "srr": srr_te["p"],
            "crr": crr["p"],
            "stacking": ens_te.get("stacking"),
        },
        "crr_deployed": crr["deployed"],
        "crr_certified": bool(crr["certified"]),
        "n_test": int(len(y_te)),
    }


def ipcw_weights_for_test(
    raw: pd.DataFrame,
    pids_te: np.ndarray,
    horizon: float,
    exclude_pids: set[str],
) -> tuple[np.ndarray, dict]:
    """Fit Ĝ on non-Test raw patients; return weights aligned to pids_te."""
    fit = raw.loc[~raw["patient_id"].isin(exclude_pids)].copy()
    G = km_censoring_survival(fit["time"].to_numpy(), fit["event"].to_numpy())
    # Map test patients to raw times
    te = raw.set_index("patient_id").reindex(pids_te)
    if te["time"].isna().any():
        missing = int(te["time"].isna().sum())
        raise RuntimeError(f"{missing} Test patients missing from raw survival table")
    pack = binary_at_horizon(te["time"].to_numpy(), te["event"].to_numpy(), horizon)
    # Rebuild weights with G fit off Test (not the pack's G which uses te only)
    t_star = np.minimum(te["time"].to_numpy(), horizon)
    g = np.clip(G(t_star), 1e-3, 1.0)
    w = np.zeros(len(pids_te), dtype=float)
    ev = pack["evaluable"]
    w[ev] = 1.0 / g[ev]
    if ev.any():
        w[ev] = w[ev] / w[ev].mean()
    ww = w[ev]
    ess = float((ww.sum() ** 2) / np.sum(ww**2)) if ev.any() and np.sum(ww**2) > 0 else float("nan")
    meta = {
        "n_fit_G": int(len(fit)),
        "n_test": int(len(pids_te)),
        "n_evaluable_test": int(ev.sum()),
        "n_censored_pre_horizon_test": int((~ev).sum()),
        "weight_mean": float(w[ev].mean()) if ev.any() else float("nan"),
        "weight_max": float(w[ev].max()) if ev.any() else float("nan"),
        "ess": ess,
        "ess_ratio": float(ess / len(ww)) if ev.any() else float("nan"),
        "G_at_horizon_mean": float(g[ev].mean()) if ev.any() else float("nan"),
    }
    return w, meta


def paired_delta_boot(y, p_a, p_b, w, n_boot=1000, seed=0):
    """Bootstrap CI for weighted mean(ℓ_a − ℓ_b)."""
    d = case_losses(y, p_a) - case_losses(y, p_b)
    rng = np.random.default_rng(seed)
    n = len(d)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ww = w[idx]
        if ww.sum() <= 0:
            continue
        stats.append(float(np.sum(ww * d[idx]) / np.sum(ww)))
    point = float(np.sum(w * d) / np.sum(w)) if w.sum() > 0 else float("nan")
    lo, hi = np.quantile(stats, [0.025, 0.975]) if stats else (float("nan"), float("nan"))
    return {"delta": point, "ci": [float(lo), float(hi)]}


def fmt(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and x != x):
            return "---"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "---"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="+", default=["metabric", "tcga_brca"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default="outputs/ipcw_sens")
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"
    paper.mkdir(parents=True, exist_ok=True)

    summary = {"cohorts": {}}
    rows_tex = []

    for key in args.cohorts:
        spec = RAW_SPECS[key]
        cfg = yaml.safe_load(spec["config"].read_text())
        print(f"=== {key}: fit holdout predictions ===", flush=True)
        cohort = load_cohort_from_config(cfg, ROOT)
        hold = fit_test_predictions(cfg, cohort)
        raw = _load_raw_survival(spec)
        exclude = set(hold["pids_te"].tolist())
        w, wmeta = ipcw_weights_for_test(raw, hold["pids_te"], spec["horizon"], exclude)
        y = hold["y_te"]
        methods = [
            ("ref", "Ref"),
            ("crr", r"CRR-Boot (primary $\gamma{=}0.01$)"),
            ("srr", "SRR uncapped"),
            ("stacking", "Stacking"),
        ]
        # Primary CRR refuses ⇒ use ref predictions (γ=0 CRR ≡ SRR uncapped on METABRIC).
        if not hold.get("crr_certified", False):
            hold["p"]["crr"] = hold["p"]["ref"]
        cohort_rows = {"weights": wmeta, "methods": {}, "ref_name": hold["ref_name"]}
        print(
            f"[{key}] n_te={hold['n_test']} CRR deploy={hold.get('crr_deployed')} "
            f"certified={hold.get('crr_certified')} "
            f"G_fit={wmeta['n_fit_G']} w_max={wmeta['weight_max']:.3f} "
            f"ESS={wmeta['ess']:.1f} ({100*wmeta['ess_ratio']:.0f}% of n)",
            flush=True,
        )
        # Sync CC ΔNLL CIs with main-paper Table~\ref{tab:clinical_delta}
        out_sum = ROOT / cfg.get("output_dir", f"outputs/{key}") / "summary.json"
        main_boot = {}
        if out_sum.exists():
            pl = json.loads(out_sum.read_text()).get("patient_level") or {}
            main_boot = pl.get("bootstrap_vs_ref") or {}
        for mkey, lab in methods:
            p = hold["p"].get(mkey)
            if p is None:
                continue
            cc = evaluate_probs(y, p)
            nll_w = weighted_nll(y, p, w)
            br_w = weighted_brier(y, p, w)
            cohort_rows["methods"][mkey] = {
                "label": lab,
                "nll_cc": cc["nll"],
                "nll_ipcw": nll_w,
                "brier_cc": cc["brier"],
                "brier_ipcw": br_w,
            }
            print(
                f"  {lab}: NLL CC={cc['nll']:.4f} IPCW={nll_w:.4f} "
                f"Brier CC={cc['brier']:.4f} IPCW={br_w:.4f}",
                flush=True,
            )

        # ΔNLL vs ref (CRR primary, SRR, stacking)
        for mkey in ("crr", "srr", "stacking"):
            p = hold["p"].get(mkey)
            if p is None:
                continue
            # Primary refused CRR ⇒ Δ=0 (do not reuse γ=0 / SRR clinical bootstrap).
            if mkey == "crr" and not hold.get("crr_certified", False):
                d_cc = {"delta": 0.0, "ci": [0.0, 0.0], "source": "primary_refuse"}
                d_w = {"delta": 0.0, "ci": [0.0, 0.0], "source": "primary_refuse"}
                cohort_rows["methods"][mkey]["delta_cc"] = d_cc
                cohort_rows["methods"][mkey]["delta_ipcw"] = d_w
                continue
            # CC CI: reuse main clinical bootstrap so Table 7 matches Table 5
            mb = main_boot.get(mkey) or {}
            if mb.get("ci95") is not None:
                d_cc = {
                    "delta": float(mb.get("delta", np.nan)),
                    "ci": [float(mb["ci95"][0]), float(mb["ci95"][1])],
                    "source": "clinical_delta",
                }
            else:
                d_cc = paired_delta_boot(
                    y, p, hold["p"]["ref"], np.ones_like(w), n_boot=args.n_boot, seed=cfg["seed"] + 11
                )
                d_cc["source"] = "recomputed"
            d_w = paired_delta_boot(
                y, p, hold["p"]["ref"], w, n_boot=args.n_boot, seed=cfg["seed"] + 12
            )
            d_w["source"] = "ipcw_bootstrap"
            cohort_rows["methods"][mkey]["delta_cc"] = d_cc
            cohort_rows["methods"][mkey]["delta_ipcw"] = d_w

        summary["cohorts"][key] = cohort_rows

        # TeX rows: Ref / CRR / SRR / Stacking
        name = "METABRIC" if key == "metabric" else "TCGA-BRCA"
        first = True
        for mkey, lab in methods:
            m = cohort_rows["methods"].get(mkey)
            if not m:
                continue
            delta = ""
            if "delta_cc" in m:
                dc, dw = m["delta_cc"], m["delta_ipcw"]
                delta = (
                    f"{fmt(dc['delta'])} [{fmt(dc['ci'][0])},{fmt(dc['ci'][1])}] & "
                    f"{fmt(dw['delta'])} [{fmt(dw['ci'][0])},{fmt(dw['ci'][1])}]"
                )
            else:
                delta = "--- & ---"
            left = (
                name
                + rf" (ESS={wmeta['ess']:.0f}, $w_{{\max}}$={wmeta['weight_max']:.2f})"
                if first
                else ""
            )
            first = False
            rows_tex.append(
                f"{left} & {lab} & {fmt(m['nll_cc'])} & {fmt(m['nll_ipcw'])} & "
                f"{fmt(m['brier_cc'])} & {fmt(m['brier_ipcw'])} & {delta} \\\\"
            )
        rows_tex.append(r"\midrule")

    if rows_tex and rows_tex[-1] == r"\midrule":
        rows_tex.pop()

    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # Collect ESS footnote strings
    ess_bits = []
    for key, crow in summary["cohorts"].items():
        lab = "METABRIC" if key == "metabric" else "TCGA-BRCA"
        wm = crow["weights"]
        ess_bits.append(
            rf"{lab}: ESS${{=}}${wm['ess']:.0f}/{wm['n_test']} "
            rf"($w_{{\max}}{{=}}{wm['weight_max']:.2f}$)"
        )

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{IPCW survival sensitivity on horizon-evaluable Test "
        r"(models frozen; same holdout fit as the main analysis). "
        r"Complete-case (CC) $\Delta\mathrm{NLL}$ CIs are synchronized with "
        r"Table~\ref{tab:clinical_delta}; IPCW columns reweight by "
        r"$w_i{=}1/\widehat G(\min(T_i,\tau))$ with Kaplan--Meier censoring "
        r"survival $\widehat G$ fit on non-Test raw patients (including "
        r"early-censored). Effective sample size "
        r"$\mathrm{ESS}{=}(\sum w_i)^2/\sum w_i^2$ and $w_{\max}$ are reported "
        r"in the cohort stub. $\Delta\mathrm{NLL}$ is method$-$ref "
        r"(negative $=$ better than ref). "
        r"\textbf{CRR-Boot (primary $\gamma{=}0.01$)} equals ref when the gate "
        r"refuses; the $\gamma{=}0$ CRR sensitivity coincides with uncapped \SRR\ "
        r"on METABRIC and is omitted. "
        + "(" + "; ".join(ess_bits) + ".)}",
        r"\label{tab:ipcw_sens}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Cohort & Method & NLL (CC) & NLL (IPCW) & Brier (CC) & Brier (IPCW) & "
        r"$\Delta$NLL (CC) & $\Delta$NLL (IPCW) \\",
        r"\midrule",
        *rows_tex,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    text = "\n".join(tex)
    (out / "ipcw_sens.tex").write_text(text)
    (paper / "ipcw_sens.tex").write_text(text)
    print("Wrote", out / "ipcw_sens.tex", paper / "ipcw_sens.tex")


if __name__ == "__main__":
    main()
