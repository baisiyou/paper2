#!/usr/bin/env python3
"""Finite-partition RIC* sensitivity on clinical cohorts.

Uses quantile bins on router feature u_entropy (J=8) and cell-wise hard argmin
on Train+Cal, evaluated on Test---the finite-partition plug-in from Prop.~7/8 /
Appendix matched-oracle simulator, applied to real METABRIC / TCGA runs.

Outputs paper/tables/ric_partition_clinical.tex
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
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import PRIMARY, _slice  # noqa: E402
from srr.baselines import calibrate_predictions, fit_baselines, predict_proba_bundle  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402
from srr.eom import build_eom_features  # noqa: E402
from srr.metrics import nll as metric_nll  # noqa: E402
from srr.oracle import finite_partition_hard_oracle  # noqa: E402
from srr.reference import select_reference  # noqa: E402


def run_partition(cfg: dict, *, n_cells: int = 8) -> dict:
    cohort = load_cohort_from_config(cfg, ROOT)
    frame = cohort.frame
    feats = cohort.feature_cols
    ratios = cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])
    splits = patient_level_split(frame, seed=cfg["seed"], ratios=ratios)
    assert_patient_level(frame, splits)

    X_tr, y_tr = _slice(frame, splits["train"], feats)
    X_cal, y_cal = _slice(frame, splits["cal"], feats)
    X_te, y_te = _slice(frame, splits["test"], feats)

    bundle = fit_baselines(X_tr, y_tr, seed=cfg["seed"])
    bundle = calibrate_predictions(bundle, X_cal, y_cal, method=cfg["calibration"])
    probs_cal = predict_proba_bundle(bundle, X_cal, calibrated=True)
    probs_te = predict_proba_bundle(bundle, X_te, calibrated=True)
    ref_name, ref_rule = select_reference(probs_cal, y_cal, configured=cfg.get("ref_name"))

    probs_cal_p = {k: probs_cal[k] for k in PRIMARY}
    probs_te_p = {k: probs_te[k] for k in PRIMARY}
    probs_tr = predict_proba_bundle(bundle, X_tr, calibrated=True)
    probs_tr_p = {k: probs_tr[k] for k in PRIMARY}
    eom_cal = build_eom_features(frame.loc[splits["cal"]], probs_cal_p, ref_name)
    eom_te = build_eom_features(frame.loc[splits["test"]], probs_te_p, ref_name)
    z_cal = eom_cal["u_entropy"].to_numpy(dtype=float)
    z_te = eom_te["u_entropy"].to_numpy(dtype=float)

    probs_fit = {k: np.concatenate([probs_tr_p[k], probs_cal_p[k]]) for k in PRIMARY}
    y_fit = np.concatenate([y_tr, y_cal])
    z_fit = np.concatenate([
        build_eom_features(frame.loc[splits["train"]], probs_tr_p, ref_name)["u_entropy"].to_numpy(),
        z_cal,
    ])

    y_all = np.concatenate([y_fit, y_te])
    z_all = np.concatenate([z_fit, z_te])
    probs_all = {k: np.concatenate([probs_fit[k], probs_te_p[k]]) for k in PRIMARY}
    fit_mask = np.concatenate([
        np.ones(len(y_fit), dtype=bool),
        np.zeros(len(y_te), dtype=bool),
    ])
    eval_mask = np.concatenate([
        np.zeros(len(y_fit), dtype=bool),
        np.ones(len(y_te), dtype=bool),
    ])

    part_te = finite_partition_hard_oracle(
        y_all,
        probs_all,
        z_all,
        names=list(PRIMARY),
        n_cells=n_cells,
        fit_mask=fit_mask,
        eval_mask=eval_mask,
    )

    l_ref = metric_nll(y_te, probs_te_p[ref_name])

    return {
        "cohort": cfg.get("source", "unknown"),
        "ref_name": ref_name,
        "ref_rule": ref_rule,
        "n_cells": n_cells,
        "z_feature": "u_entropy",
        "l_ref": l_ref,
        "l_partition_test": part_te["loss"],
        "delta_pop_partition": l_ref - part_te["loss"],
        "dominates_ref": part_te["loss"] <= l_ref + 1e-9,
        "pick_freq": part_te["pick_freq"],
        "n_test": int(len(y_te)),
    }


def _load_ric_star_from_summary(cohort: str) -> float | None:
    path = ROOT / "outputs" / cohort / "summary.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())
    pl = s.get("patient_level") or s
    m = (pl.get("metrics") or {}).get("O_RIC_star") or {}
    v = m.get("nll")
    return float(v) if v is not None else None


def write_tex(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Finite-partition plug-in selector on clinical Test ($J{=}8$ quantile bins on "
        r"router feature $u_{\mathrm{entropy}}$; cell-wise argmin fit on Train$+$Cal). "
        r"$\widehat{\Delta}_{\mathrm{pop}}^{\mathrm{part}}{=}L_{\mathrm{ref}}{-}L_{\mathrm{part}}$ "
        r"on Test (positive $=$ plug-in beats ref). Contrasts with GBM-regression "
        r"$\widehat{\mathrm{RIC}}^\star$ proxy in Table~\ref{tab:clinical_delta} when the "
        r"proxy fails dominance.}",
        r"\label{tab:ric_partition_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cohort & Ref & $L_{\mathrm{ref}}$ & $L_{\mathrm{part}}$ & "
        r"$\widehat{\Delta}_{\mathrm{pop}}^{\mathrm{part}}$ & "
        r"$L_{\widehat{\mathrm{RIC}}^\star}$ & Dominates ref? \\",
        r"\midrule",
    ]
    for r in rows:
        cohort = str(r["cohort"]).replace("_", r"\_")
        star = r.get("l_ric_star_proxy")
        star_s = f"{star:.3f}" if star is not None and star == star else "---"
        dom = "yes" if r.get("dominates_ref") else "no"
        lines.append(
            f"{cohort} & {r['ref_name']} & {r['l_ref']:.3f} & {r['l_partition_test']:.3f} & "
            f"{r['delta_pop_partition']:.3f} & {star_s} & {dom} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["configs/metabric.yaml", "configs/tcga.yaml"])
    ap.add_argument("--n-cells", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "ric_partition")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"

    rows = []
    for cfg_path in args.configs:
        cfg = yaml.safe_load(Path(cfg_path).read_text())
        star = _load_ric_star_from_summary(cfg.get("source", ""))
        row = run_partition(cfg, n_cells=args.n_cells)
        row["l_ric_star_proxy"] = star
        rows.append(row)
        tag = row["cohort"]
        (args.out_dir / f"{tag}.json").write_text(json.dumps(row, indent=2))
        print(json.dumps(row, indent=2))

    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    write_tex(rows, paper / "ric_partition_clinical.tex")
    print("Wrote", paper / "ric_partition_clinical.tex")


if __name__ == "__main__":
    main()
