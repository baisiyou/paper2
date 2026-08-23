#!/usr/bin/env python3
"""CRR-Boot empirical calibration across Cert sizes and null families.

Covers clinical-regime n ∈ {30,40,100,300,500} and non-Gaussian tails
(exact laws; see paper Appendix app:boot_families):
  gaussian_clip  — d ~ N(μ, σ²), clip to [-B,B]; σ=0.05, B=-log(ε), ε=1e-6
  skewed         — E~Exp(scale=2σ); d = E - 2σ + μ; clip
  heavy_tail     — T~t_3; d = (0.7σ)T + μ; clip
  rare_outlier   — N(μ,σ²) with Prob 0.02 replace by ±min(0.95B, |μ|+5σ)

Do NOT exact-recenter draws to empirical mean μ (collapses Type-I).

Outputs under outputs/boot_n_calib/ and paper/tables + figures.
Reported paper tables used --n-seeds 400 --n-boot 400.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.certify import certify_from_differences, difference_loss_bound  # noqa: E402
from srr.canonical_io import load_cert_d  # noqa: E402

NS = (30, 40, 100, 300, 500)
FAMILIES = ("gaussian_clip", "skewed", "heavy_tail", "rare_outlier")
MUS_NULL = (0.0, 0.01)  # Type-I / harmful
MUS_ALT = (-0.02, -0.01, -0.005)  # power


def _clip_only(d: np.ndarray, B: float) -> np.ndarray:
    return np.clip(d, -B, B)


def sample_d(
    rng: np.random.Generator,
    n: int,
    mu: float,
    family: str,
    *,
    B: float,
    sigma: float = 0.05,
) -> np.ndarray:
    """Draw d_i with approximate population mean μ (do NOT exact-recenter).

    Exact recentering would force emp_mean=0 and collapse Boot Type-I to ~0,
    which is not the clinical regime (Cert means fluctuate).
    """
    if family == "gaussian_clip":
        return _clip_only(rng.normal(mu, sigma, size=n), B)
    if family == "skewed":
        # centred Exp then shift to μ (population approx)
        raw = rng.exponential(scale=sigma * 2.0, size=n)
        d = raw - 1.0 * (sigma * 2.0) + mu  # Exp mean = scale
        return _clip_only(d, B)
    if family == "heavy_tail":
        # Student-t df=3 has heavy tails; scale then shift
        d = rng.standard_t(df=3, size=n) * (sigma * 0.7) + mu
        return _clip_only(d, B)
    if family == "rare_outlier":
        d = rng.normal(mu, sigma, size=n)
        mask = rng.random(n) < 0.02
        signs = rng.choice(np.array([-1.0, 1.0]), size=n)
        d = np.where(mask, signs * min(B * 0.95, abs(mu) + 5 * sigma), d)
        return _clip_only(d, B)
    raise ValueError(family)


def run_empirical_resample(
    *,
    n_seeds: int = 400,
    n_boot: int = 600,
    alpha: float = 0.05,
    eps: float = 1e-6,
    out_dir: Path,
) -> list[dict]:
    """Resample locked clinical cert_d vectors (boundary null = centered draws)."""
    if load_cert_d is None:
        raise RuntimeError("srr.canonical_io unavailable")
    B = difference_loss_bound(eps)
    cohorts = {
        "METABRIC": load_cert_d("METABRIC"),
        "TCGA-BRCA": load_cert_d("TCGA-BRCA"),
    }
    rows = []
    empirical_ns = (39, 100, 327, 500)
    for label, d_full in cohorts.items():
        if d_full is None or len(d_full) < 10:
            continue
        d_full = np.asarray(d_full, dtype=float)
        d_null = d_full - float(np.mean(d_full))  # boundary null μ≈0
        for i in range(n_seeds):
            seed = 90_000 + 37 * i
            rng = np.random.default_rng(seed)
            for n in empirical_ns:
                for role, pool in (("null", d_null), ("alt", d_full)):
                    idx = rng.integers(0, len(pool), size=n)
                    d = pool[idx]
                    cert = certify_from_differences(
                        d,
                        alpha=alpha,
                        n_boot=n_boot,
                        seed=seed + n,
                        method="bootstrap",
                        bound=B,
                        margin_gamma=0.0,
                    )
                    rows.append(
                        {
                            "cohort": label,
                            "role": role,
                            "seed": seed,
                            "n": n,
                            "n_draw": int(len(d)),
                            "emp_mean": cert.mean_D,
                            "U_boot": cert.U,
                            "passes": int(cert.certified),
                        }
                    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "empirical_resample.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for label in cohorts:
        if cohorts[label] is None:
            continue
        for role in ("null", "alt"):
            for n in empirical_ns:
                sub = [
                    r
                    for r in rows
                    if r["cohort"] == label and r["role"] == role and r["n"] == n
                ]
                if not sub:
                    continue
                summary.append(
                    {
                        "cohort": label,
                        "role": role,
                        "n": n,
                        "P_pass": float(np.mean([r["passes"] for r in sub])),
                        "mean_U": float(np.mean([r["U_boot"] for r in sub])),
                    }
                )
    if not summary:
        raise RuntimeError("empirical resample produced no rows; check canonical cert_d")
    paper_tab = ROOT / "paper" / "tables"
    cap_emp = (
        r"\caption{Empirical $d_i$ resampling null: draw $n$ Cert losses with replacement "
        r"from locked clinical \texttt{cert\_d} (METABRIC/TCGA). "
        r"Null pool centers the vector ($\mu{\approx}0$); alt pool uses the raw vector. "
        rf"Percentile Boot, $\alpha={alpha}$, $n_{{\mathrm{{boot}}}}={n_boot}$, "
        rf"{n_seeds} seeds. Complements parametric families in "
        r"Table~\ref{tab:boot_n_typeI}.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap_emp,
        r"\label{tab:boot_empirical_resample}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(empirical_ns) + "}",
        r"\toprule",
        r"Cohort & Role & " + " & ".join(rf"$n{{=}}{n}$" for n in empirical_ns) + r" \\",
        r"\midrule",
    ]
    for label in cohorts:
        if cohorts[label] is None:
            continue
        for role in ("null", "alt"):
            cells = [label, role]
            for n in empirical_ns:
                hits = [
                    s for s in summary if s["cohort"] == label and s["role"] == role and s["n"] == n
                ]
                cells.append(f"{hits[0]['P_pass']:.3f}" if hits else "---")
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (out_dir / "boot_empirical_resample.tex").write_text("\n".join(lines))
    paper_tab.mkdir(parents=True, exist_ok=True)
    (paper_tab / "boot_empirical_resample.tex").write_text("\n".join(lines))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=600)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--out-dir", default="outputs/boot_n_calib")
    ap.add_argument(
        "--empirical",
        action="store_true",
        help="Also run cert_d resampling null from canonical METABRIC/TCGA summaries",
    )
    ap.add_argument(
        "--empirical-only",
        action="store_true",
        help="Only run empirical cert_d resampling (skip parametric families)",
    )
    args = ap.parse_args()

    B = difference_loss_bound(args.eps)
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.empirical_only:
        emp = run_empirical_resample(
            n_seeds=args.n_seeds,
            n_boot=args.n_boot,
            alpha=args.alpha,
            eps=args.eps,
            out_dir=out,
        )
        print("Empirical resample summary:", emp)
        return

    rows = []
    total = args.n_seeds * len(NS) * len(FAMILIES) * (len(MUS_NULL) + len(MUS_ALT))
    done = 0
    for i in range(args.n_seeds):
        seed = 50_000 + 31 * i
        rng = np.random.default_rng(seed)
        for n in NS:
            for fam in FAMILIES:
                for mu in (*MUS_NULL, *MUS_ALT):
                    d = sample_d(rng, n, mu, fam, B=B, sigma=args.sigma)
                    cert = certify_from_differences(
                        d,
                        alpha=args.alpha,
                        n_boot=args.n_boot,
                        seed=seed + n,
                        method="bootstrap",
                        bound=B,
                        margin_gamma=0.0,
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "n": n,
                            "family": fam,
                            "true_mu": mu,
                            "emp_mean": cert.mean_D,
                            "U_boot": cert.U,
                            "passes": int(cert.certified),
                            "B_boot": cert.B_cert,
                        }
                    )
                    done += 1
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/{args.n_seeds}] seeds (~{done}/{total} cells)")

    # write seeds
    with (out / "seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # summarize
    summary = []
    for n in NS:
        for fam in FAMILIES:
            for mu in (*MUS_NULL, *MUS_ALT):
                sub = [r for r in rows if r["n"] == n and r["family"] == fam and r["true_mu"] == mu]
                p = float(np.mean([r["passes"] for r in sub]))
                summary.append(
                    {
                        "n": n,
                        "family": fam,
                        "true_mu": mu,
                        "n_seeds": len(sub),
                        "P_pass": p,
                        "mean_U": float(np.mean([r["U_boot"] for r in sub])),
                        "role": "null" if mu >= 0 else "alt",
                    }
                )
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # LaTeX: Type-I at μ=0 by n × family (Boot only)
    cap1 = (
        r"\caption{CRR-Boot empirical pass rate "
        r"$P(U_{\mathrm{Boot}}{<}{-}\gamma)$ at true $\mu{=}{-}\gamma$ with "
        r"$\gamma{=}0$ across Cert sizes matching clinical regimes "
        r"(METABRIC ${\sim}327$, TCGA ${\sim}39$, I-SPY fold ${\sim}29$) and "
        rf"null families (Appendix~\ref{{app:boot_families}}; {args.n_seeds} seeds, "
        rf"$\alpha{{=}}{args.alpha}$, $n_{{\mathrm{{boot}}}}{{=}}{args.n_boot}$, "
        rf"$\sigma{{=}}{args.sigma}$, $\varepsilon{{=}}10^{{-6}}$). "
        r"Rates near $\alpha$ are \emph{consistent with} nominal level---not a "
        r"verified finite-sample bound. At small $n$, \emph{skewed} nulls inflate "
        r"Type~I most clearly; heavy-tail / rare-outlier effects are milder but "
        r"still visible.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap1,
        r"\label{tab:boot_n_typeI}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(NS) + "}",
        r"\toprule",
        r"Null family & " + " & ".join(rf"$n{{=}}{n}$" for n in NS) + r" \\",
        r"\midrule",
    ]
    for fam in FAMILIES:
        cells = [fam.replace("_", r"\_")]
        for n in NS:
            hit = next(s for s in summary if s["n"] == n and s["family"] == fam and s["true_mu"] == 0.0)
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (out / "boot_n_typeI.tex").write_text("\n".join(lines))
    paper_tab = ROOT / "paper" / "tables"
    paper_tab.mkdir(parents=True, exist_ok=True)
    (paper_tab / "boot_n_typeI.tex").write_text("\n".join(lines))

    # Power at μ=-0.01 by n × family
    cap2 = (
        r"\caption{CRR-Boot power $P(U_{\mathrm{Boot}}{<}{-}\gamma)$ at true "
        r"$\mu{=}{-0.01}$ with $\gamma{=}0$ vs.\ Cert size and distribution family "
        rf"(Appendix~\ref{{app:boot_families}}; {args.n_seeds} seeds, "
        rf"$\sigma{{=}}{args.sigma}$). "
        r"Power collapses at $n{\sim}30$--$40$ "
        r"(TCGA/I-SPY regime) even when $\mu{<}{-}\gamma$.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap2,
        r"\label{tab:boot_n_power}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(NS) + "}",
        r"\toprule",
        r"Family & " + " & ".join(rf"$n{{=}}{n}$" for n in NS) + r" \\",
        r"\midrule",
    ]
    for fam in FAMILIES:
        cells = [fam.replace("_", r"\_")]
        for n in NS:
            hit = next(s for s in summary if s["n"] == n and s["family"] == fam and abs(s["true_mu"] + 0.01) < 1e-12)
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (out / "boot_n_power.tex").write_text("\n".join(lines))
    (paper_tab / "boot_n_power.tex").write_text("\n".join(lines))

    # Figure: Type-I and power vs n for gaussian + heavy_tail
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=False)
    for ax, mu, title in (
        (axes[0], 0.0, r"Type-I: true $\mu=0$"),
        (axes[1], -0.01, r"Power: true $\mu=-0.01$"),
    ):
        for fam, style in (
            ("gaussian_clip", ("o-", "#5E81AC")),
            ("heavy_tail", ("s--", "#BF616A")),
            ("rare_outlier", ("^-.", "#D08770")),
            ("skewed", ("d:", "#A3BE8C")),
        ):
            xs, ys = [], []
            for n in NS:
                hit = next(
                    s
                    for s in summary
                    if s["n"] == n and s["family"] == fam and abs(s["true_mu"] - mu) < 1e-12
                )
                xs.append(n)
                ys.append(hit["P_pass"])
            ax.plot(xs, ys, style[0], color=style[1], label=fam, ms=5)
        if mu == 0.0:
            ax.axhline(args.alpha, color="#888", ls="--", lw=1, label=rf"$\alpha={args.alpha}$")
        ax.set_xscale("log")
        ax.set_xticks(list(NS))
        ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
        ax.set_xlabel(r"Cert size $n$")
        ax.set_ylabel(r"$P(U_{\mathrm{Boot}}<0)$")
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig_path = out / "boot_n_calib.png"
    fig.savefig(fig_path, dpi=170)
    plt.close()
    paper_fig = ROOT / "paper" / "figures" / "boot_n_calib.png"
    paper_fig.parent.mkdir(parents=True, exist_ok=True)
    paper_fig.write_bytes(fig_path.read_bytes())

    payload = {
        "alpha": args.alpha,
        "n_seeds": args.n_seeds,
        "n_boot": args.n_boot,
        "ns": list(NS),
        "families": list(FAMILIES),
        "summary": summary,
        "note": (
            "Empirical Boot pass rates only; not finite-sample guarantees. "
            "Compare to clinical Cert sizes METABRIC≈327, TCGA≈39, I-SPY≈29/fold."
        ),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2))
    print("Wrote", out)
    # print key Type-I row
    for n in (30, 40, 300, 500):
        g = next(s for s in summary if s["n"] == n and s["family"] == "gaussian_clip" and s["true_mu"] == 0)
        h = next(s for s in summary if s["n"] == n and s["family"] == "heavy_tail" and s["true_mu"] == 0)
        print(f"n={n} gaussian TypeI={g['P_pass']:.3f} heavy={h['P_pass']:.3f}")

    if args.empirical:
        emp = run_empirical_resample(
            n_seeds=min(args.n_seeds, 400),
            n_boot=args.n_boot,
            alpha=args.alpha,
            eps=args.eps,
            out_dir=out,
        )
        print("Empirical resample summary:", emp[:4], "...")


if __name__ == "__main__":
    main()
