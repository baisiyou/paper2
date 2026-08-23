#!/usr/bin/env python3
"""Strong-reference synthetic recoverability audit.

Re-runs the synthetic CRR pipeline under:
  - weak_lr:     ref_name=lr (main-paper mechanism setting)
  - best_single: Cal-NLL argmin among {LR,GBM,MLP}
and reports hard vs soft ceilings (RIC* vs stacking) under each ref.

Also writes a hard-vs-soft diagnostic table without requiring stacking as the
router reference (stacking is the soft ceiling; RIC* is the hard ceiling).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import run_once  # noqa: E402
from srr.canonical_io import SUMMARY_PATHS, load_patient_level  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402


def _nll(pl: dict, key: str) -> float:
    return float(pl["metrics"][key]["nll"])


def _row(mode: str, pl: dict) -> dict:
    ref = pl["ref_name"]
    l_ref = _nll(pl, "ref")
    l_o3 = _nll(pl, "O3_hindsight")
    l_ric_star = _nll(pl, "O_RIC_star")
    l_ric = _nll(pl, "O_RIC")
    l_stack = _nll(pl, "stacking")
    l_crr = _nll(pl, "crr")
    l_srr = _nll(pl, "srr")
    # Hard recoverability vs this ref (proxy): L_ref - L_RIC*
    d_pop_hat = l_ref - l_ric_star
    d_hind = l_ref - l_o3
    # Soft ceiling vs this ref
    d_soft = l_ref - l_stack
    # Hard-vs-soft gap (positive ⇒ soft beats hard selector)
    d_mix = l_ric_star - l_stack
    boot = pl.get("bootstrap_crr_minus_ref_nll") or {}
    return {
        "ref_mode": mode,
        "ref_name": ref,
        "ref_rule": pl.get("ref_rule"),
        "nll_ref": l_ref,
        "nll_crr": l_crr,
        "nll_srr": l_srr,
        "nll_stacking": l_stack,
        "nll_ric_star": l_ric_star,
        "nll_ric": l_ric,
        "nll_o3": l_o3,
        "delta_hind": d_hind,
        "delta_pop_hat": d_pop_hat,
        "delta_soft_vs_ref": d_soft,
        "delta_mix_hard_minus_soft": d_mix,
        "U_boot": pl.get("U_boot"),
        "crr_certified": pl.get("crr_certified"),
        "crr_deployed": pl.get("crr_deployed"),
        "delta_crr_nll": boot.get("delta"),
        "delta_crr_ci": boot.get("ci95"),
        "switch_rate_srr": pl.get("switch_rate_srr"),
        "pop_unidentified": bool(d_pop_hat < 0),
    }


def _tex(rows: list[dict], path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Strong-reference synthetic recoverability audit. "
        r"\texttt{weak\_lr}: intentional weak reference (main mechanism setting). "
        r"\texttt{best\_single}: Cal-NLL argmin among \{LR,GBM,MLP\}. "
        r"$\widehat{\Delta}_{\mathrm{pop}}{=}L_{\mathrm{ref}}-L_{\widehat{\mathrm{RIC}}^\star}$; "
        r"$\Delta_{\mathrm{soft}}{=}L_{\mathrm{ref}}-L_{\mathrm{stack}}$; "
        r"$\Delta_{\mathrm{mix}}{=}L_{\widehat{\mathrm{RIC}}^\star}-L_{\mathrm{stack}}$ "
        r"(positive $\Rightarrow$ soft mixture beats hard selector). "
        r"Negative $\widehat{\Delta}_{\mathrm{pop}}$ $=$ unidentified (proxy failure).}",
        r"\label{tab:strong_ref_synth}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Mode & Ref & $L_{\mathrm{ref}}$ & $L_{\mathrm{CRR}}$ & $L_{\mathrm{stack}}$ & "
        r"$L_{\widehat{\mathrm{RIC}}^\star}$ & $\Delta_{\mathrm{hind}}$ & "
        r"$\widehat{\Delta}_{\mathrm{hard}}$ & $\widehat{\Delta}_{\mathrm{soft}}$ & "
        r"$\widehat{\Delta}_{\mathrm{comb}}$ \\",
        r"\midrule",
    ]
    for r in rows:
        dpop = r["delta_pop_hat"]
        dpop_s = (
            rf"\textbf{{unid.}} ({dpop:.3f})"
            if r["pop_unidentified"]
            else f"{dpop:.3f}"
        )
        mode_s = r["ref_mode"].replace("_", r"\_")
        lines.append(
            f"{mode_s} & {r['ref_name']} & "
            f"{r['nll_ref']:.3f} & {r['nll_crr']:.3f} & {r['nll_stacking']:.3f} & "
            f"{r['nll_ric_star']:.3f} & {r['delta_hind']:.3f} & {dpop_s} & "
            f"{r['delta_soft_vs_ref']:.3f} & {r['delta_mix_hard_minus_soft']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    path.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out-dir", default="outputs/strong_ref_synth")
    ap.add_argument("--skip-leakage", action="store_true", default=True)
    args = ap.parse_args()

    base = yaml.safe_load((ROOT / args.config).read_text())
    base["leakage_control"] = False if args.skip_leakage else base.get("leakage_control", True)
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"
    paper.mkdir(parents=True, exist_ok=True)

    modes = {
        "weak_lr": {"ref_name": "lr", "from_canonical": True},
        "best_single": {"ref_name": None, "from_canonical": False},  # Cal argmin
    }
    rows = []
    payloads = {}
    for mode, override in modes.items():
        if override.get("from_canonical"):
            print(f"=== strong-ref mode={mode} (canonical Synthetic summary) ===")
            pl = load_patient_level("Synthetic")
            row = _row(mode, pl)
            rows.append(row)
            payloads[mode] = {"patient_level": pl, "row": row, "source": str(SUMMARY_PATHS["Synthetic"])}
            continue
        cfg = copy.deepcopy(base)
        if override["ref_name"] is None:
            cfg.pop("ref_name", None)
        else:
            cfg["ref_name"] = override["ref_name"]
        cfg["output_dir"] = str(out / mode)
        print(f"=== strong-ref mode={mode} ref_name={cfg.get('ref_name')} ===")
        cohort = load_cohort_from_config(cfg, ROOT)
        splits = patient_level_split(
            cohort.frame,
            seed=cfg["seed"],
            ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
        )
        assert_patient_level(cohort.frame, splits)
        pl = run_once(splits, cohort, cfg, tag=f"strong_ref_{mode}")
        row = _row(mode, pl)
        rows.append(row)
        payloads[mode] = {"patient_level": pl, "row": row}
        (out / mode).mkdir(parents=True, exist_ok=True)
        (out / mode / "summary.json").write_text(json.dumps({"patient_level": pl}, indent=2, default=str))
        print(
            f"  ref={row['ref_name']} L_ref={row['nll_ref']:.4f} CRR={row['nll_crr']:.4f} "
            f"stack={row['nll_stacking']:.4f} RIC*={row['nll_ric_star']:.4f} "
            f"d_pop={row['delta_pop_hat']:.4f} d_mix={row['delta_mix_hard_minus_soft']:.4f} "
            f"BootPass={row['crr_certified']}"
        )

    # Soft-ceiling summary: under best_single, does stacking still beat RIC*?
    best = next(r for r in rows if r["ref_mode"] == "best_single")
    soft_note = {
        "claim": (
            "If Δ_mix>0 under best_single ref, soft mixtures exploit diversity "
            "that hard selection cannot; CRR/hard routing is then structurally limited."
        ),
        "best_single_delta_mix": best["delta_mix_hard_minus_soft"],
        "best_single_delta_pop_hat": best["delta_pop_hat"],
        "best_single_delta_soft": best["delta_soft_vs_ref"],
    }

    summary = {"modes": rows, "soft_ceiling_note": soft_note}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _tex(rows, out / "strong_ref_synth.tex")
    _tex(rows, paper / "strong_ref_synth.tex")
    print("Wrote", out / "summary.json", paper / "strong_ref_synth.tex")


if __name__ == "__main__":
    main()
