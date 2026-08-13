#!/usr/bin/env python3
"""METABRIC repeated patient-level 4-way splits: Boot gate vs Test gain.

For each seed: full Train→Cal→Cert→Test pipeline (leakage control off).
Reports P(pass), P(Test ΔNLL<0 | pass), E[ΔNLL|pass], Cert–Test sign agreement.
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
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/metabric.yaml")
    ap.add_argument("--n-seeds", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out-dir", default="outputs/metabric_repeats")
    args = ap.parse_args()

    base = yaml.safe_load((ROOT / args.config).read_text())
    base["leakage_control"] = False
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"
    paper.mkdir(parents=True, exist_ok=True)

    print("Loading METABRIC cohort once...")
    cohort = load_cohort_from_config(base, ROOT)
    rows = []
    for i in range(args.n_seeds):
        seed = args.seed_base + 17 * i
        cfg = copy.deepcopy(base)
        cfg["seed"] = seed
        cfg["output_dir"] = str(out / f"seed_{seed}")
        print(f"[{i+1}/{args.n_seeds}] seed={seed}")
        splits = patient_level_split(
            cohort.frame,
            seed=seed,
            ratios=tuple(cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])),
        )
        assert_patient_level(cohort.frame, splits)
        pl = run_once(splits, cohort, cfg, tag=f"mb_rep_{seed}")
        boot = pl.get("bootstrap_crr_minus_ref_nll") or pl.get("bootstrap_vs_ref", {}).get("crr") or {}
        d_test = boot.get("delta")
        if d_test is None and "crr" in pl.get("metrics", {}) and "ref" in pl.get("metrics", {}):
            d_test = float(pl["metrics"]["crr"]["nll"] - pl["metrics"]["ref"]["nll"])
        mean_d_cert = (pl.get("certification") or {}).get("mean_D", pl.get("d_diagnostics", {}).get("mean"))
        row = {
            "seed": seed,
            "ref_name": pl.get("ref_name"),
            "n_cert": pl.get("n_cert"),
            "mean_D_cert": mean_d_cert,
            "U_boot": pl.get("U_boot"),
            "U_formal": pl.get("U_formal"),
            "crr_certified": bool(pl.get("crr_certified")),
            "crr_deployed": pl.get("crr_deployed"),
            "delta_test_nll": d_test,
            "delta_test_ci": boot.get("ci95"),
            "nll_ref": pl["metrics"]["ref"]["nll"],
            "nll_crr": pl["metrics"]["crr"]["nll"],
            "nll_stacking": pl["metrics"].get("stacking", {}).get("nll"),
            "nll_srr": pl["metrics"].get("srr", {}).get("nll"),
        }
        rows.append(row)
        (out / f"seed_{seed}.json").write_text(json.dumps(row, indent=2, default=str))

    passes = [r for r in rows if r["crr_certified"]]
    fails = [r for r in rows if not r["crr_certified"]]
    d_all = np.array([r["delta_test_nll"] for r in rows], dtype=float)
    d_pass = np.array([r["delta_test_nll"] for r in passes], dtype=float) if passes else np.array([])
    d_fail = np.array([r["delta_test_nll"] for r in fails], dtype=float) if fails else np.array([])

    def _safe_mean(a):
        return float(np.mean(a)) if len(a) else float("nan")

    def _frac_neg(a):
        return float(np.mean(a < 0)) if len(a) else float("nan")

    # Sign consistency: Cert mean_D and Test Δ same sign (0 counted as non-agree with nonzero)
    sign_agree = []
    for r in rows:
        c, t = r["mean_D_cert"], r["delta_test_nll"]
        if c is None or t is None or c != c or t != t:
            continue
        sign_agree.append(float(np.sign(c) == np.sign(t)) if (c != 0 or t != 0) else 1.0)

    corr = float("nan")
    xs = np.array([r["mean_D_cert"] for r in rows], dtype=float)
    ys = np.array([r["delta_test_nll"] for r in rows], dtype=float)
    mask = np.isfinite(xs) & np.isfinite(ys)
    if mask.sum() >= 3 and np.std(xs[mask]) > 0 and np.std(ys[mask]) > 0:
        corr = float(np.corrcoef(xs[mask], ys[mask])[0, 1])

    agg = {
        "n_seeds": args.n_seeds,
        "seed_base": args.seed_base,
        "P_boot_pass": float(np.mean([r["crr_certified"] for r in rows])),
        "P_test_improve": _frac_neg(d_all),
        "P_test_improve_given_pass": _frac_neg(d_pass),
        "P_test_improve_given_fail": _frac_neg(d_fail),
        "E_delta_test": _safe_mean(d_all),
        "E_delta_test_given_pass": _safe_mean(d_pass),
        "E_delta_test_given_fail": _safe_mean(d_fail),
        "P_wrong_deploy_given_pass": float(np.mean(d_pass > 0)) if len(d_pass) else float("nan"),
        "P_sign_agree_cert_test": float(np.mean(sign_agree)) if sign_agree else float("nan"),
        "corr_cert_meanD_test_delta": corr,
        "median_U_boot": float(np.median([r["U_boot"] for r in rows if r["U_boot"] == r["U_boot"]])),
        "mean_stacking_nll": _safe_mean(np.array([r["nll_stacking"] for r in rows], dtype=float)),
        "mean_crr_nll": _safe_mean(np.array([r["nll_crr"] for r in rows], dtype=float)),
        "mean_ref_nll": _safe_mean(np.array([r["nll_ref"] for r in rows], dtype=float)),
    }

    payload = {"aggregate": agg, "rows": rows}
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=str))

    def fmt(x, nd=3):
        try:
            if x != x:
                return "---"
            return f"{float(x):.{nd}f}"
        except Exception:
            return "---"

    n_seeds = args.n_seeds
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{METABRIC repeated patient-level 4-way splits "
            r"($N_{\mathrm{seeds}}{=}"
            + str(n_seeds)
            + r"$; "
            r"full Train$\to$Cal$\to$Cert$\to$Test; leakage control off). "
            r"Pass $=$ $U_{\mathrm{Boot}}{<}{-}\gamma$ at primary $\gamma{=}0.01$ "
            r"($\gamma{=}0$ reported as sensitivity). "
            r"Test improve $=$ $\Delta\mathrm{NLL}{<}0$ (CRR$-$ref). "
            r"The key practical question is whether the Boot gate \emph{enriches} "
            r"positive Test runs: $P(\Delta{<}0\mid\mathrm{pass})$ vs.\ $P(\Delta{<}0)$.}"
        ),
        r"\label{tab:metabric_repeats}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Quantity & Estimate \\",
        r"\midrule",
        r"$P(\mathrm{Boot\ pass})$ & " + fmt(agg["P_boot_pass"]) + r" \\",
        r"$P(\Delta_{\mathrm{Test}}{<}0)$ & " + fmt(agg["P_test_improve"]) + r" \\",
        r"$P(\Delta_{\mathrm{Test}}{<}0\mid\mathrm{pass})$ & "
        + fmt(agg["P_test_improve_given_pass"])
        + r" \\",
        r"$P(\Delta_{\mathrm{Test}}{<}0\mid\mathrm{fail})$ & "
        + fmt(agg["P_test_improve_given_fail"])
        + r" \\",
        r"$\mathbb{E}[\Delta_{\mathrm{Test}}\mid\mathrm{pass}]$ & "
        + fmt(agg["E_delta_test_given_pass"])
        + r" \\",
        r"$\mathbb{E}[\Delta_{\mathrm{Test}}\mid\mathrm{fail}]$ & "
        + fmt(agg["E_delta_test_given_fail"])
        + r" \\",
        r"$P(\Delta_{\mathrm{Test}}{>}0\mid\mathrm{pass})$ (wrong deploy) & "
        + fmt(agg["P_wrong_deploy_given_pass"])
        + r" \\",
        r"$P(\mathrm{sign}\,\bar D_{\mathrm{Cert}}=\mathrm{sign}\,\Delta_{\mathrm{Test}})$ & "
        + fmt(agg["P_sign_agree_cert_test"])
        + r" \\",
        r"$\mathrm{Corr}(\bar D_{\mathrm{Cert}},\Delta_{\mathrm{Test}})$ & "
        + fmt(agg["corr_cert_meanD_test_delta"])
        + r" \\",
        r"Mean NLL ref / CRR / stacking & "
        + fmt(agg["mean_ref_nll"])
        + " / "
        + fmt(agg["mean_crr_nll"])
        + " / "
        + fmt(agg["mean_stacking_nll"])
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (out / "metabric_repeats.tex").write_text("\n".join(tex))
    (paper / "metabric_repeats.tex").write_text("\n".join(tex))
    print(json.dumps(agg, indent=2))
    print("Wrote", out / "summary.json", paper / "metabric_repeats.tex")


if __name__ == "__main__":
    main()
