#!/usr/bin/env python3
"""Compare CRR-Boot UCB variants on null/alt families and clinical Cert d_i.

Variants: percentile (default), studentized, BCa, one-sided t, median bootstrap,
Wilcoxon signed-rank.

Reuses null families from run_boot_n_calib.py (Appendix app:boot_families).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_boot_n_calib import FAMILIES, NS, sample_d  # noqa: E402
from run_pipeline import run_once  # noqa: E402
from srr.bootstrap_ucb import BOOT_VARIANTS, bootstrap_ucb_all_variants  # noqa: E402
from srr.certify import difference_loss_bound  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import patient_level_split  # noqa: E402

VARIANT_LABELS = {
    "percentile": "Percentile",
    "studentized": "Studentized",
    "bca": "BCa",
    "t_one_sided": "One-sided $t$",
    "median_boot": "Median boot.",
    "wilcoxon": "Wilcoxon",
}

MUS_NULL = (0.0,)
MUS_ALT = (-0.01,)
KEY_NS_TYPEI = (30, 40, 100)
KEY_N_POWER = 300


def _clinical_tables(
    *,
    n_boot: int,
    alpha: float,
    paper_tab: Path,
    out: Path,
) -> dict:
    rows = []
    variant_rows = []
    for label, cfg_path in (
        ("METABRIC", "configs/metabric.yaml"),
        ("TCGA-BRCA", "configs/tcga.yaml"),
    ):
        cfg = yaml.safe_load((ROOT / cfg_path).read_text())
        cohort = load_cohort_from_config(cfg, ROOT)
        splits = patient_level_split(
            cohort.frame,
            seed=int(cfg["seed"]),
            ratios=cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]),
        )
        pl = run_once(splits, cohort, cfg, tag=f"bootvar_{label}")
        d = np.asarray(pl["cert_d"], dtype=float)
        pids = np.asarray(pl["cert_patient_ids"])
        diag = pl.get("d_diagnostics") or {}
        rows.append(
            {
                "cohort_label": label,
                "n_cert": int(pl["n_cert"]),
                "n_event": int(pl.get("n_cert_events", 0)),
                "skew": float(diag.get("skew", float("nan"))),
                "kurtosis_excess": float(diag.get("kurtosis_excess", float("nan"))),
                "max_abs_d": float(diag.get("max_abs", float("nan"))),
                "mean_D": float(diag.get("mean", float("nan"))),
            }
        )
        variants = bootstrap_ucb_all_variants(
            d,
            patient_ids=pids,
            alpha=alpha,
            n_boot=n_boot,
            seed=7,
            margin_gamma=0.01,
        )
        for variant, payload in variants.items():
            variant_rows.append({"cohort": label, "variant": variant, **payload})
    clin_tex = _tex_clinical_diag(rows, variant_rows)
    (paper_tab / "boot_variants_clinical.tex").write_text(clin_tex)
    (out / "boot_variants_clinical.tex").write_text(clin_tex)
    return {"diagnostics": rows, "pass_at_gamma001": variant_rows}


def run_simulation(
    *,
    n_seeds: int,
    n_boot: int,
    alpha: float,
    sigma: float,
    eps: float,
    margin_gamma: float,
) -> list[dict]:
    B = difference_loss_bound(eps)
    rows = []
    for i in range(n_seeds):
        seed = 90_000 + 37 * i
        rng = np.random.default_rng(seed)
        for n in NS:
            for fam in FAMILIES:
                for mu in (*MUS_NULL, *MUS_ALT):
                    d = sample_d(rng, n, mu, fam, B=B, sigma=sigma)
                    variants = bootstrap_ucb_all_variants(
                        d,
                        alpha=alpha,
                        n_boot=n_boot,
                        seed=seed + n,
                        margin_gamma=margin_gamma,
                    )
                    for variant, info in variants.items():
                        rows.append(
                            {
                                "seed": seed,
                                "n": n,
                                "family": fam,
                                "true_mu": mu,
                                "variant": variant,
                                "U": info["U"],
                                "passes": int(info["passes"]),
                                "role": "null" if mu >= -margin_gamma else "alt",
                            }
                        )
        if (i + 1) % 25 == 0:
            print(f"  seeds {i+1}/{n_seeds}")
    return rows


def _summarize(rows: list[dict]) -> list[dict]:
    summary = []
    keys = {(r["n"], r["family"], r["true_mu"], r["variant"]) for r in rows}
    for n, fam, mu, variant in sorted(keys):
        sub = [r for r in rows if (r["n"], r["family"], r["true_mu"], r["variant"]) == (n, fam, mu, variant)]
        summary.append(
            {
                "n": n,
                "family": fam,
                "true_mu": mu,
                "variant": variant,
                "P_pass": float(np.mean([r["passes"] for r in sub])),
                "mean_U": float(np.mean([r["U"] for r in sub])),
                "n_seeds": len(sub),
                "role": sub[0]["role"],
            }
        )
    return summary


def _tex_typeI(summary: list[dict], n_seeds: int, alpha: float, sigma: float) -> str:
    cap = (
        r"\caption{Bootstrap UCB variant comparison: boundary Type~I "
        r"$P(\mathrm{pass})$ at $\mu{=}0$, $\gamma{=}0$, $\alpha{=}0.05$, "
        rf"$n_{{\mathrm{{boot}}}}{{=}}400$, $\sigma{{=}}{sigma}$, four null families "
        r"(Appendix~\ref{app:boot_families}; "
        rf"{n_seeds} seeds). Percentile is the implemented CRR-Boot gate. "
        r"Skewed nulls at $n\in\{30,40\}$ inflate Type~I for all variants; "
        r"none fully corrects skew at clinical Cert sizes.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap,
        r"\label{tab:boot_variants_typeI}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Variant & $n{=}30$ skewed & $n{=}40$ skewed & $n{=}100$ skewed \\",
        r"\midrule",
    ]
    for variant in BOOT_VARIANTS:
        cells = [VARIANT_LABELS[variant]]
        for n in KEY_NS_TYPEI:
            hit = next(
                s
                for s in summary
                if s["variant"] == variant and s["n"] == n and s["family"] == "skewed" and s["true_mu"] == 0.0
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_power(summary: list[dict], n_seeds: int) -> str:
    cap = (
        r"\caption{Bootstrap UCB variant power at $\mu{=}{-}0.01$, $\gamma{=}0$, "
        f"$n{{=}}300$, gaussian null family ({n_seeds} seeds). "
        r"Studentized and BCa can be slightly sharper than percentile at large $n$; "
        r"all variants remain power-starved at $n{\sim}30$--$40$.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap,
        r"\label{tab:boot_variants_power}",
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"Variant & $P(\mathrm{pass})$ at $n{=}300$ \\",
        r"\midrule",
    ]
    for variant in BOOT_VARIANTS:
        hit = next(
            s
            for s in summary
            if s["variant"] == variant
            and s["n"] == KEY_N_POWER
            and s["family"] == "gaussian_clip"
            and abs(s["true_mu"] + 0.01) < 1e-12
        )
        lines.append(f"{VARIANT_LABELS[variant]} & {hit['P_pass']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_clinical_diag(diag_rows: list[dict], variants_at_gamma: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Real Cert $d_i{=}L_{\mathrm{SRR}}{-}L_{\mathrm{ref}}$ diagnostics "
        r"(uncapped \SRR\ vs.\ ref on virgin Cert) and bootstrap variant pass at "
        r"primary $\gamma{=}0.01$ (Y/N).}",
        r"\label{tab:boot_variants_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrr" + "c" * len(BOOT_VARIANTS) + "}",
        r"\toprule",
        r"Cohort & $n$ & skew & kurt & $\max|d|$ & $\bar D$ & "
        + " & ".join(VARIANT_LABELS[v] for v in BOOT_VARIANTS)
        + r" \\",
        r"\midrule",
    ]
    for row in diag_rows:
        cells = [
            row["cohort_label"],
            str(row["n_cert"]),
            f"{row['skew']:.2f}",
            f"{row['kurtosis_excess']:.2f}",
            f"{row['max_abs_d']:.2f}",
            f"{row['mean_D']:.3f}",
        ]
        for variant in BOOT_VARIANTS:
            hit = next(
                v for v in variants_at_gamma if v["cohort"] == row["cohort_label"] and v["variant"] == variant
            )
            cells.append("Y" if hit["passes"] else "N")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=400)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--margin-gamma", type=float, default=0.0)
    ap.add_argument("--skip-clinical", action="store_true")
    ap.add_argument("--out-dir", default="outputs/boot_variants")
    args = ap.parse_args()

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paper_tab = ROOT / "paper" / "tables"
    paper_tab.mkdir(parents=True, exist_ok=True)

    print("=== simulation ===")
    rows = run_simulation(
        n_seeds=args.n_seeds,
        n_boot=args.n_boot,
        alpha=args.alpha,
        sigma=args.sigma,
        eps=args.eps,
        margin_gamma=args.margin_gamma,
    )
    summary = _summarize(rows)

    with (out / "seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    typeI_tex = _tex_typeI(summary, args.n_seeds, args.alpha, args.sigma)
    power_tex = _tex_power(summary, args.n_seeds)
    (paper_tab / "boot_variants_typeI.tex").write_text(typeI_tex)
    (paper_tab / "boot_variants_power.tex").write_text(power_tex)
    (out / "boot_variants_typeI.tex").write_text(typeI_tex)
    (out / "boot_variants_power.tex").write_text(power_tex)

    clinical_payload = {}
    if not args.skip_clinical:
        print("=== clinical Cert d_i ===")
        clinical_payload = _clinical_tables(
            n_boot=args.n_boot, alpha=args.alpha, paper_tab=paper_tab, out=out
        )

    payload = {
        "alpha": args.alpha,
        "n_seeds": args.n_seeds,
        "n_boot": args.n_boot,
        "margin_gamma": args.margin_gamma,
        "summary": summary,
        "clinical": clinical_payload,
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2, default=str))
    print("Wrote", paper_tab / "boot_variants_typeI.tex", paper_tab / "boot_variants_power.tex")
    if clinical_payload:
        print("Wrote", paper_tab / "boot_variants_clinical.tex")

    # Console highlights
    perc = next(s for s in summary if s["variant"] == "percentile" and s["n"] == 30 and s["family"] == "skewed" and s["true_mu"] == 0)
    bca = next(s for s in summary if s["variant"] == "bca" and s["n"] == 30 and s["family"] == "skewed" and s["true_mu"] == 0)
    print(f"Type-I n=30 skewed: percentile={perc['P_pass']:.3f} bca={bca['P_pass']:.3f}")


if __name__ == "__main__":
    main()
