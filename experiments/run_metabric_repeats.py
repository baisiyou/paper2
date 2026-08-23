#!/usr/bin/env python3
"""METABRIC repeated patient-level 4-way splits: Boot gate vs ungated SRR Test gain.

Gate (explanatory): Boot pass at primary γ=0.01 on Cert.
Outcome (fixed, never gated): ΔSRR,Test = L_SRR − L_ref on Test.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import run_once  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import assert_patient_level, patient_level_split  # noqa: E402

PRIMARY_GAMMA = 0.01


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = p + z**2 / (2 * n)
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    return float((centre - margin) / denom), float((centre + margin) / denom)


def _beta_binomial_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Jeffreys (Beta(1/2,1/2)) equal-tailed interval."""
    if n <= 0:
        return float("nan"), float("nan")
    lo = float(stats.beta.ppf(alpha / 2, k + 0.5, n - k + 0.5))
    hi = float(stats.beta.ppf(1 - alpha / 2, k + 0.5, n - k + 0.5))
    return lo, hi


def _bootstrap_conditional(
    rows: list[dict],
    *,
    n_boot: int = 2000,
    seed: int = 7,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(rows)
    if n == 0:
        return {}
    improve_pass: list[float] = []
    improve_fail: list[float] = []
    mean_pass: list[float] = []
    harm_pass: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = [rows[i] for i in idx]
        passes = [r for r in sample if r["gate_pass"]]
        fails = [r for r in sample if not r["gate_pass"]]
        d_pass = np.array([r["delta_srr_test"] for r in passes], dtype=float)
        d_fail = np.array([r["delta_srr_test"] for r in fails], dtype=float)
        if passes:
            improve_pass.append(float(np.mean([r["delta_srr_improve"] for r in passes])))
            mean_pass.append(float(np.mean(d_pass)))
            harm_pass.append(float(np.mean(d_pass > 0)))
        if len(fails):
            improve_fail.append(float(np.mean([r["delta_srr_improve"] for r in fails])))
    out: dict[str, tuple[float, float]] = {}
    if improve_pass:
        out["P_improve_pass"] = tuple(np.quantile(improve_pass, [0.025, 0.975]).tolist())
        out["E_delta_pass"] = tuple(np.quantile(mean_pass, [0.025, 0.975]).tolist())
        out["P_harm_pass"] = tuple(np.quantile(harm_pass, [0.025, 0.975]).tolist())
    if improve_fail:
        out["P_improve_fail"] = tuple(np.quantile(improve_fail, [0.025, 0.975]).tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/metabric.yaml")
    ap.add_argument("--n-seeds", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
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
        m = pl["metrics"]
        nll_ref = float(m["ref"]["nll"])
        nll_srr = float(m["srr"]["nll"])
        delta_srr = nll_srr - nll_ref
        u_boot = pl.get("U_boot")
        gate_pass = bool(u_boot is not None and u_boot == u_boot and u_boot < -PRIMARY_GAMMA)
        mean_d_cert = (pl.get("certification") or {}).get("mean_D", pl.get("d_diagnostics", {}).get("mean"))
        soft_cert = (pl.get("certification_soft") or {}).get("weighted_ensemble") or {}
        u_soft = soft_cert.get("U")
        nll_mix = (m.get("weighted_ensemble") or {}).get("nll")
        delta_mix = float(nll_mix - nll_ref) if nll_mix is not None else float("nan")
        soft_pass = bool(u_soft is not None and u_soft == u_soft and u_soft < -PRIMARY_GAMMA)
        mix_margin_improve = bool(delta_mix < -PRIMARY_GAMMA) if delta_mix == delta_mix else False
        row = {
            "seed": seed,
            "ref_name": pl.get("ref_name"),
            "n_cert": pl.get("n_cert"),
            "mean_D_cert": mean_d_cert,
            "U_boot": u_boot,
            "gate_pass": gate_pass,
            "U_soft_mix": u_soft,
            "soft_gate_pass": soft_pass,
            "mean_D_soft_cert": soft_cert.get("mean_D"),
            "delta_srr_test": delta_srr,
            "delta_mix_test": delta_mix,
            "delta_srr_improve": bool(delta_srr < 0),
            "delta_mix_improve": bool(delta_mix < 0) if delta_mix == delta_mix else False,
            "delta_mix_margin_improve": mix_margin_improve,
            "nll_ref": nll_ref,
            "nll_srr": nll_srr,
            "nll_mix": nll_mix,
            "nll_stacking": m.get("stacking", {}).get("nll"),
            "nll_crr": m.get("crr", {}).get("nll"),
            "delta_crr_test": float(m["crr"]["nll"] - nll_ref),
        }
        rows.append(row)
        (out / f"seed_{seed}.json").write_text(json.dumps(row, indent=2, default=str))

    passes = [r for r in rows if r["gate_pass"]]
    fails = [r for r in rows if not r["gate_pass"]]
    d_srr = np.array([r["delta_srr_test"] for r in rows], dtype=float)
    d_srr_pass = np.array([r["delta_srr_test"] for r in passes], dtype=float) if passes else np.array([])
    d_srr_fail = np.array([r["delta_srr_test"] for r in fails], dtype=float) if fails else np.array([])

    def _safe_mean(a):
        return float(np.mean(a)) if len(a) else float("nan")

    def _frac_neg(a):
        return float(np.mean(a < 0)) if len(a) else float("nan")

    def _frac_lt(a, thr: float):
        return float(np.mean(a < thr)) if len(a) else float("nan")

    xs = np.array([r["mean_D_cert"] for r in rows], dtype=float)
    ys = d_srr
    mask = np.isfinite(xs) & np.isfinite(ys)
    corr = float("nan")
    if mask.sum() >= 3 and np.std(xs[mask]) > 0 and np.std(ys[mask]) > 0:
        corr = float(np.corrcoef(xs[mask], ys[mask])[0, 1])

    n_pass = len(passes)
    n_fail = len(fails)
    k_pass_improve = int(sum(r["delta_srr_improve"] for r in passes))
    k_fail_improve = int(sum(r["delta_srr_improve"] for r in fails))
    ci_pass_w = _wilson_ci(k_pass_improve, n_pass) if n_pass else (float("nan"), float("nan"))
    ci_fail_w = _wilson_ci(k_fail_improve, n_fail) if n_fail else (float("nan"), float("nan"))
    ci_pass_bb = _beta_binomial_ci(k_pass_improve, n_pass) if n_pass else (float("nan"), float("nan"))
    ci_fail_bb = _beta_binomial_ci(k_fail_improve, n_fail) if n_fail else (float("nan"), float("nan"))
    boot_ci = _bootstrap_conditional(rows, n_boot=args.n_boot, seed=args.seed_base)

    soft_passes = [r for r in rows if r["soft_gate_pass"]]
    soft_fails = [r for r in rows if not r["soft_gate_pass"]]
    d_mix = np.array([r["delta_mix_test"] for r in rows], dtype=float)
    d_mix_pass = np.array([r["delta_mix_test"] for r in soft_passes], dtype=float) if soft_passes else np.array([])
    d_mix_fail = np.array([r["delta_mix_test"] for r in soft_fails], dtype=float) if soft_fails else np.array([])
    n_soft_pass = len(soft_passes)
    k_soft_pass_improve = int(sum(r["delta_mix_improve"] for r in soft_passes))
    k_soft_fail_improve = int(sum(r["delta_mix_improve"] for r in soft_fails))
    ci_soft_pass = _wilson_ci(k_soft_pass_improve, n_soft_pass) if n_soft_pass else (float("nan"), float("nan"))
    ci_soft_fail = _wilson_ci(k_soft_fail_improve, len(soft_fails)) if soft_fails else (float("nan"), float("nan"))
    xs_soft = np.array([r["mean_D_soft_cert"] for r in rows], dtype=float)
    mask_soft = np.isfinite(xs_soft) & np.isfinite(d_mix)
    corr_soft = float("nan")
    if mask_soft.sum() >= 3 and np.std(xs_soft[mask_soft]) > 0 and np.std(d_mix[mask_soft]) > 0:
        corr_soft = float(np.corrcoef(xs_soft[mask_soft], d_mix[mask_soft])[0, 1])

    k_soft_pass_margin = int(sum(r["delta_mix_margin_improve"] for r in soft_passes))
    k_soft_fail_margin = int(sum(r["delta_mix_margin_improve"] for r in soft_fails))
    ci_soft_pass_margin = _wilson_ci(k_soft_pass_margin, n_soft_pass) if n_soft_pass else (float("nan"), float("nan"))
    ci_soft_fail_margin = _wilson_ci(k_soft_fail_margin, len(soft_fails)) if soft_fails else (float("nan"), float("nan"))

    agg = {
        "n_seeds": args.n_seeds,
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
        "n_fail": n_fail,
        "wilson_P_srr_improve_given_pass": list(ci_pass_w),
        "wilson_P_srr_improve_given_fail": list(ci_fail_w),
        "beta_P_srr_improve_given_pass": list(ci_pass_bb),
        "beta_P_srr_improve_given_fail": list(ci_fail_bb),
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
        "wilson_P_mix_improve_given_soft_pass": list(ci_soft_pass),
        "wilson_P_mix_improve_given_soft_fail": list(ci_soft_fail),
        "wilson_P_mix_margin_improve_given_soft_pass": list(ci_soft_pass_margin),
        "wilson_P_mix_margin_improve_given_soft_fail": list(ci_soft_fail_margin),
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

    def fmt_ci(lo, hi, nd=3):
        if lo != lo or hi != hi:
            return "---"
        return f"[{lo:.{nd}f}, {hi:.{nd}f}]"

    n_seeds = args.n_seeds
    bb_pass = fmt_ci(*agg["beta_P_srr_improve_given_pass"])
    bb_fail = fmt_ci(*agg["beta_P_srr_improve_given_fail"])
    boot_pass = fmt_ci(*(boot_ci.get("P_improve_pass") or (float("nan"), float("nan"))))
    boot_ep = fmt_ci(*(boot_ci.get("E_delta_pass") or (float("nan"), float("nan"))))
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{METABRIC repeated patient-level 4-way splits "
            r"($N_{\mathrm{seeds}}{=}"
            + str(n_seeds)
            + r"$; full Train$\to$Cal$\to$Cert$\to$Test; leakage control off). "
            r"\textbf{Gate} (explanatory): $U_{\mathrm{Boot}}{<}{-}\gamma$ at primary "
            r"$\gamma{=}0.01$ on Cert. \textbf{Outcome} (fixed candidate, never gated): "
            r"$\Delta_{\mathrm{SRR,Test}}{=}L_{\mathrm{SRR}}{-}L_{\mathrm{ref}}$ on Test. "
            r"Improve rates: point estimate with Beta--binomial (Jeffreys) 95\% CI; "
            r"parenthetical bootstrap 95\% CI over splits ($B{=}"
            + str(args.n_boot)
            + r"$). Gated CRR $\Delta{=}0$ on fail splits by construction---never used as outcome.}"
        ),
        r"\label{tab:metabric_repeats}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Quantity & Estimate \\",
        r"\midrule",
        r"$P(\mathrm{Boot\ pass})$ & " + fmt(agg["P_gate_pass"]) + r" \\",
        r"$P(\Delta_{\mathrm{SRR,Test}}{<}0)$ & " + fmt(agg["P_srr_improve"]) + r" \\",
        r"$P(\Delta_{\mathrm{SRR,Test}}{<}0\mid\mathrm{pass})$ & "
        + fmt(agg["P_srr_improve_given_pass"])
        + " "
        + bb_pass
        + " (boot "
        + boot_pass
        + r") \\",
        r"$P(\Delta_{\mathrm{SRR,Test}}{<}0\mid\mathrm{fail})$ & "
        + fmt(agg["P_srr_improve_given_fail"])
        + " "
        + bb_fail
        + r" \\",
        r"$\mathbb{E}[\Delta_{\mathrm{SRR,Test}}\mid\mathrm{pass}]$ & "
        + fmt(agg["E_delta_srr_given_pass"])
        + " (boot "
        + boot_ep
        + r") \\",
        r"$\mathbb{E}[\Delta_{\mathrm{SRR,Test}}\mid\mathrm{fail}]$ & "
        + fmt(agg["E_delta_srr_given_fail"])
        + r" \\",
        r"$P(\Delta_{\mathrm{SRR,Test}}{>}0\mid\mathrm{pass})$ (wrong-pass SRR) & "
        + fmt(agg["P_srr_harm_given_pass"])
        + r" \\",
        r"$\mathrm{Corr}(\bar D_{\mathrm{Cert}},\Delta_{\mathrm{SRR,Test}})$ & "
        + fmt(agg["corr_cert_meanD_delta_srr"])
        + r" \\",
        r"Mean NLL ref / SRR / stacking & "
        + fmt(agg["mean_ref_nll"])
        + " / "
        + fmt(agg["mean_srr_nll"])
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

    bb_soft_pass = fmt_ci(*agg["wilson_P_mix_improve_given_soft_pass"])
    bb_soft_fail = fmt_ci(*agg["wilson_P_mix_improve_given_soft_fail"])
    bb_soft_pass_margin = fmt_ci(*agg["wilson_P_mix_margin_improve_given_soft_pass"])
    bb_soft_fail_margin = fmt_ci(*agg["wilson_P_mix_margin_improve_given_soft_fail"])
    soft_tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        (
            r"\caption{METABRIC repeated splits: \textbf{soft} mixture-NLL gate "
            r"(same $N_{\mathrm{seeds}}{=}"
            + str(n_seeds)
            + r"$ splits as Table~\ref{tab:metabric_repeats}). "
            r"Gate: $U_{\mathrm{Boot}}^{\mathrm{soft}}{<}{-}\gamma$ ($\gamma{=}0.01$). "
            r"Outcomes (never gated): $\Delta_{\mathrm{mix,Test}}{=}L_{\mathrm{mix}}{-}L_{\mathrm{ref}}$; "
            r"margin-aligned success is $\Delta_{\mathrm{mix,Test}}{<}{-}\gamma$. "
            r"Only $n{=}"
            + str(n_soft_pass)
            + r"$ pass splits---treat pass-conditional rates as preliminary.}"
        ),
        r"\label{tab:metabric_soft_repeats}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Quantity & Estimate \\",
        r"\midrule",
        r"$P(\mathrm{soft\ pass})$ & " + fmt(agg["P_soft_gate_pass"]) + r" \\",
        r"$P(\Delta_{\mathrm{mix,Test}}{<}0)$ & " + fmt(agg["P_mix_improve"]) + r" \\",
        r"$P(\Delta_{\mathrm{mix,Test}}{<}{-}\gamma)$ & " + fmt(agg["P_mix_margin_improve"]) + r" \\",
        r"$P(\Delta_{\mathrm{mix,Test}}{<}0\mid\mathrm{pass})$ & "
        + fmt(agg["P_mix_improve_given_soft_pass"])
        + " "
        + bb_soft_pass
        + r" \\",
        r"$P(\Delta_{\mathrm{mix,Test}}{<}{-}\gamma\mid\mathrm{pass})$ & "
        + fmt(agg["P_mix_margin_improve_given_soft_pass"])
        + " "
        + bb_soft_pass_margin
        + r" \\",
        r"$P(\Delta_{\mathrm{mix,Test}}{<}0\mid\mathrm{fail})$ & "
        + fmt(agg["P_mix_improve_given_soft_fail"])
        + " "
        + bb_soft_fail
        + r" \\",
        r"$P(\Delta_{\mathrm{mix,Test}}{<}{-}\gamma\mid\mathrm{fail})$ & "
        + fmt(agg["P_mix_margin_improve_given_soft_fail"])
        + " "
        + bb_soft_fail_margin
        + r" \\",
        r"$\mathbb{E}[\Delta_{\mathrm{mix,Test}}\mid\mathrm{pass}]$ & "
        + fmt(agg["E_delta_mix_given_soft_pass"])
        + r" \\",
        r"$\mathbb{E}[\Delta_{\mathrm{mix,Test}}\mid\mathrm{fail}]$ & "
        + fmt(agg["E_delta_mix_given_soft_fail"])
        + r" \\",
        r"$\mathrm{Corr}(\bar D_{\mathrm{Cert}}^{\mathrm{soft}},\Delta_{\mathrm{mix,Test}})$ & "
        + fmt(agg["corr_soft_meanD_delta_mix"])
        + r" \\",
        r"Mean NLL ref / mixture & "
        + fmt(agg["mean_ref_nll"])
        + " / "
        + fmt(agg["mean_mix_nll"])
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (out / "metabric_soft_repeats.tex").write_text("\n".join(soft_tex))
    (paper / "metabric_soft_repeats.tex").write_text("\n".join(soft_tex))
    print(json.dumps(agg, indent=2, default=str))
    print("Wrote", out / "summary.json", paper / "metabric_repeats.tex", paper / "metabric_soft_repeats.tex")


if __name__ == "__main__":
    main()
