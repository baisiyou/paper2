#!/usr/bin/env python3
"""Rewrite metabric_repeats.tex under primary γ=0.01 (γ=0 as sensitivity)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _stats(rows, gamma: float):
    for r in rows:
        r["delta_srr"] = float(r["nll_srr"] - r["nll_ref"])
        r["delta_stack"] = float(r["nll_stacking"] - r["nll_ref"])
        r["delta_mix"] = float(
            r.get("delta_mix", r.get("nll_mix", np.nan) - r.get("nll_ref_re", r["nll_ref"]))
        )
        r["pass"] = float(r["U_boot"]) < -gamma
        # Under γ-gate: refuse ⇒ CRR = ref; pass ⇒ use uncapped SRR Test NLL
        # (pipeline stored nll_crr under γ=0; recompute for the analysis γ).
        r["nll_crr_g"] = float(r["nll_srr"] if r["pass"] else r["nll_ref"])

    passes = [r for r in rows if r["pass"]]
    fails = [r for r in rows if not r["pass"]]
    n = len(rows)
    n_pass = len(passes)
    n_fail = len(fails)
    ds = np.array([r["delta_srr"] for r in rows])
    dsp = np.array([r["delta_srr"] for r in passes]) if passes else np.array([])
    dsf = np.array([r["delta_srr"] for r in fails]) if fails else np.array([])
    dst = np.array([r["delta_stack"] for r in rows])
    dmx = np.array([r["delta_mix"] for r in rows], dtype=float)
    n_soft_pass = int(sum(1 for r in rows if r.get("soft_pass_primary")))

    def mean(a):
        return float(np.mean(a)) if len(a) else float("nan")

    xs = np.array([r["mean_D_cert"] for r in rows], float)
    ys = ds
    m = np.isfinite(xs) & np.isfinite(ys)
    corr = float(np.corrcoef(xs[m], ys[m])[0, 1]) if m.sum() >= 3 else float("nan")
    sign = float(np.mean(np.sign(xs[m]) == np.sign(ys[m]))) if m.sum() else float("nan")

    return {
        "n": n,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_srr_imp": int(np.sum(ds < 0)),
        "n_srr_imp_pass": int(np.sum(dsp < 0)) if len(dsp) else 0,
        "n_srr_imp_fail": int(np.sum(dsf < 0)) if len(dsf) else 0,
        "n_wrong_pass": int(np.sum(dsp > 0)) if len(dsp) else 0,
        "n_stack_imp": int(np.sum(dst < 0)),
        "n_mix_imp": int(np.sum(np.isfinite(dmx) & (dmx < 0))),
        "mean_dsp": mean(dsp),
        "mean_dsf": mean(dsf),
        "mean_dst": mean(dst),
        "mean_dmx": mean(dmx[np.isfinite(dmx)]),
        "n_soft_pass": n_soft_pass,
        "corr": corr,
        "sign": sign,
        "mean_ref": mean(np.array([r["nll_ref"] for r in rows], float)),
        "mean_crr": mean(np.array([r["nll_crr_g"] for r in rows], float)),
        "mean_srr": mean(np.array([r["nll_srr"] for r in rows], float)),
        "mean_stack": mean(np.array([r["nll_stacking"] for r in rows], float)),
        "mean_mix": mean(
            np.array([r.get("nll_mix", np.nan) for r in rows], float)
        ),
    }


def _soft_gate(rows, gamma: float):
    """Operational mix-NLL gate: Test mix iff Cert U < -γ, else ref."""
    d = np.array([float(r["delta_mix"]) for r in rows], float)
    nll_ref = np.array(
        [float(r.get("nll_ref_re", r["nll_ref"])) for r in rows], float
    )
    nll_mix = np.array([float(r["nll_mix"]) for r in rows], float)
    passed = np.array([float(r["U_soft_mix"]) < -gamma for r in rows])
    n_pass = int(passed.sum())
    n_fail = int((~passed).sum())
    nll_gated = np.where(passed, nll_mix, nll_ref)
    dp, df = d[passed], d[~passed]

    def mean(a):
        return float(np.mean(a)) if len(a) else float("nan")

    return {
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_imp": int(np.sum(d < 0)),
        "n_margin": int(np.sum(d < -gamma)),
        "n_imp_pass": int(np.sum(dp < 0)) if n_pass else 0,
        "n_margin_pass": int(np.sum(dp < -gamma)) if n_pass else 0,
        "n_imp_fail": int(np.sum(df < 0)) if n_fail else 0,
        "n_margin_fail": int(np.sum(df < -gamma)) if n_fail else 0,
        "n_harm_pass": int(np.sum(dp > 0)) if n_pass else 0,
        "mean_d_pass": mean(dp),
        "mean_d_fail": mean(df),
        "mean_ref": mean(nll_ref),
        "mean_always": mean(nll_mix),
        "mean_gated": mean(nll_gated),
        "mean_d_always": mean(d),
        "mean_d_gated": mean(nll_gated - nll_ref),
        "gain_captured": float(
            (mean(nll_ref) - mean(nll_gated)) / (mean(nll_ref) - mean(nll_mix))
        )
        if mean(nll_mix) < mean(nll_ref)
        else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=0.01, help="Primary operational margin")
    ap.add_argument("--gamma-sens", type=float, default=0.0, help="Sensitivity margin")
    ap.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "outputs/metabric_repeats/summary.json",
    )
    args = ap.parse_args()

    raw = json.loads(args.summary.read_text())
    rows = raw["rows"]
    prim = _stats(rows, args.gamma)
    sens = _stats(rows, args.gamma_sens)
    soft = _soft_gate(rows, args.gamma)

    def fmt(x, nd=3):
        if x != x:
            return "---"
        return f"{float(x):.{nd}f}"

    n = prim["n"]
    n_pass = prim["n_pass"]
    n_fail = prim["n_fail"]

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{METABRIC \emph{split-stability} audit over "
            + str(n)
            + r" patient-level 4-way re-splits of the \emph{same} cohort "
            r"(not "
            + str(n)
            + r" populations). "
            r"Primary hard pass $=$ $U_{\mathrm{Boot}}{<}{-}\gamma$ at "
            r"$\gamma{=}0.01$ "
            + f"($\\gamma{{=}}0$: {sens['n_pass']}/{n}). "
            r"Refused CRR equals ref; enrichment uses uncapped \SRR\ "
            r"Test $\Delta\mathrm{NLL}$. Soft rows: mix-NLL vs.\ the same "
            r"splits. $L_{\mathrm{soft\text{-}gated}}$ uses mix on Boot-pass "
            r"and ref otherwise; $L_{\mathrm{always\text{-}mix}}$ is ungated. "
            r"Test outcomes $\Delta_{\mathrm{mix}}{<}0$ and "
            r"${<}{-}0.01$ (aligned with $\gamma$).}"
        ),
        r"\label{tab:metabric_repeats}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Quantity (primary $\gamma{=}0.01$) & Estimate \\",
        r"\midrule",
        r"Hard CRR Boot-pass fraction (splits) & "
        + f"{n_pass}/{n} ({fmt(n_pass/n)})"
        + r" \\",
        r"Splits with $\Delta_{\mathrm{SRR}}{<}0$ & "
        + f"{prim['n_srr_imp']}/{n} ({fmt(prim['n_srr_imp']/n)})"
        + r" \\",
        r"Among pass splits: $\Delta_{\mathrm{SRR}}{<}0$ & "
        + (
            f"{prim['n_srr_imp_pass']}/{n_pass} ({fmt(prim['n_srr_imp_pass']/n_pass)})"
            if n_pass
            else "---"
        )
        + r" \\",
        r"Among fail splits: $\Delta_{\mathrm{SRR}}{<}0$ & "
        + (
            f"{prim['n_srr_imp_fail']}/{n_fail} ({fmt(prim['n_srr_imp_fail']/n_fail)})"
            if n_fail
            else "---"
        )
        + r" \\",
        r"Mean $\Delta_{\mathrm{SRR}}$ on pass / fail splits & "
        + fmt(prim["mean_dsp"])
        + " / "
        + fmt(prim["mean_dsf"])
        + r" \\",
        r"Among pass splits: $\Delta_{\mathrm{SRR}}{>}0$ & "
        + (f"{prim['n_wrong_pass']}/{n_pass}" if n_pass else "---")
        + r" \\",
        r"Mean NLL ref / CRR($\gamma{=}0.01$) / SRR & "
        + fmt(prim["mean_ref"])
        + " / "
        + fmt(prim["mean_crr"])
        + " / "
        + fmt(prim["mean_srr"])
        + r" \\",
        r"\midrule",
        r"Soft mix-NLL Boot-pass ($\gamma{=}0.01$) & "
        + f"{soft['n_pass']}/{n} ({fmt(soft['n_pass']/n)})"
        + r" \\",
        r"Among pass: $\Delta_{\mathrm{mix}}{<}0$ / ${<}{-}0.01$ & "
        + (
            f"{soft['n_imp_pass']}/{soft['n_pass']} / "
            f"{soft['n_margin_pass']}/{soft['n_pass']}"
            if soft["n_pass"]
            else "---"
        )
        + r" \\",
        r"Among fail: $\Delta_{\mathrm{mix}}{<}0$ / ${<}{-}0.01$ & "
        + (
            f"{soft['n_imp_fail']}/{soft['n_fail']} / "
            f"{soft['n_margin_fail']}/{soft['n_fail']}"
            if soft["n_fail"]
            else "---"
        )
        + r" \\",
        r"Mean $\Delta_{\mathrm{mix}}$ on pass / fail & "
        + fmt(soft["mean_d_pass"])
        + " / "
        + fmt(soft["mean_d_fail"])
        + r" \\",
        r"Among pass: $\Delta_{\mathrm{mix}}{>}0$ & "
        + (f"{soft['n_harm_pass']}/{soft['n_pass']}" if soft["n_pass"] else "---")
        + r" \\",
        r"Mean NLL $L_{\mathrm{ref}}$ / always-mix / soft-gated & "
        + fmt(soft["mean_ref"])
        + " / "
        + fmt(soft["mean_always"])
        + " / "
        + fmt(soft["mean_gated"])
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    out = "\n".join(tex)
    (ROOT / "paper/tables/metabric_repeats.tex").write_text(out)
    jbi_tbl = ROOT / "paper/jbi/tables/metabric_repeats.tex"
    if jbi_tbl.parent.exists():
        jbi_tbl.write_text(out)
    (ROOT / "outputs/metabric_repeats/metabric_repeats.tex").write_text(out)

    summary_g = {
        "gamma_primary": args.gamma,
        "gamma_sensitivity": args.gamma_sens,
        "primary": {k: prim[k] for k in prim},
        "sensitivity_gamma0": {k: sens[k] for k in sens},
        "soft_gate_primary": {k: soft[k] for k in soft},
    }
    (ROOT / "outputs/metabric_repeats/summary_by_gamma.json").write_text(
        json.dumps(summary_g, indent=2)
    )
    print(out)
    print(
        f"primary γ={args.gamma}: n_pass={n_pass} enrich="
        f"{prim['n_srr_imp_pass']}/{n_pass}; "
        f"γ={args.gamma_sens} sens: {sens['n_pass']}/{n}; "
        f"soft-gated NLL={soft['mean_gated']:.3f} "
        f"(always-mix {soft['mean_always']:.3f}, ref {soft['mean_ref']:.3f})"
    )


if __name__ == "__main__":
    main()
