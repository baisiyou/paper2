#!/usr/bin/env python3
"""γ-margin studies with the scientifically correct designs:

A) Power table: FIXED μ, VARY γ  (pass iff U < −γ)
   → as γ↑ toward |μ|, power must fall.

B) Boundary Type-I at μ=−γ under gaussian / skewed / heavy_tail
   at clinical-small n ∈ {30,40} (and 100,300 for context).

Outputs → outputs/gamma_study2/ and paper/tables/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.certify import certify_from_differences, difference_loss_bound  # noqa: E402

GAMMAS = (0.0, 0.005, 0.01, 0.015, 0.02)
FIXED_MUS = (-0.02, -0.01)  # power: fix μ, vary γ
NS_POWER = (40, 100, 300, 500)
NS_BOUND = (30, 40, 100, 300)
FAMILIES = ("gaussian", "skewed", "heavy_tail")


def sample_d(rng, n, mu, family, B, sigma=0.05):
    """Same laws as run_boot_n_calib.sample_d (Appendix app:boot_families)."""
    if family == "gaussian":
        return np.clip(rng.normal(mu, sigma, size=n), -B, B)
    if family == "skewed":
        scale = sigma * 2.0
        raw = rng.exponential(scale=scale, size=n)
        return np.clip(raw - scale + mu, -B, B)
    if family == "heavy_tail":
        return np.clip(rng.standard_t(df=3, size=n) * (sigma * 0.7) + mu, -B, B)
    raise ValueError(family)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--out-dir", default="outputs/gamma_study2")
    args = ap.parse_args()

    B = difference_loss_bound(args.eps)
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"
    paper.mkdir(parents=True, exist_ok=True)

    rows = []

    # --- A: fixed μ, vary γ (gaussian, Boot only) ---
    for i in range(args.n_seeds):
        seed = 80_000 + 23 * i
        rng = np.random.default_rng(seed)
        for n in NS_POWER:
            for mu in FIXED_MUS:
                d = sample_d(rng, n, mu, "gaussian", B, args.sigma)
                for gamma in GAMMAS:
                    cert = certify_from_differences(
                        d,
                        alpha=args.alpha,
                        n_boot=args.n_boot,
                        seed=seed + n,
                        method="bootstrap",
                        bound=B,
                        margin_gamma=gamma,
                    )
                    rows.append(
                        {
                            "study": "fixed_mu",
                            "seed": seed,
                            "n": n,
                            "family": "gaussian",
                            "true_mu": mu,
                            "gamma": gamma,
                            "U": cert.U,
                            "passes": int(cert.certified),
                        }
                    )

        # --- B: boundary μ=−γ, families × small n ---
        for n in NS_BOUND:
            for fam in FAMILIES:
                for gamma in GAMMAS:
                    mu = -gamma
                    d = sample_d(rng, n, mu, fam, B, args.sigma)
                    cert = certify_from_differences(
                        d,
                        alpha=args.alpha,
                        n_boot=args.n_boot,
                        seed=seed + 1000 + n,
                        method="bootstrap",
                        bound=B,
                        margin_gamma=gamma,
                    )
                    rows.append(
                        {
                            "study": "boundary",
                            "seed": seed,
                            "n": n,
                            "family": fam,
                            "true_mu": mu,
                            "gamma": gamma,
                            "U": cert.U,
                            "passes": int(cert.certified),
                        }
                    )
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{args.n_seeds}]", flush=True)

    with (out / "seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def summarize(study, **filt):
        out_rows = []
        sub0 = [r for r in rows if r["study"] == study]
        keys_n = sorted({r["n"] for r in sub0})
        keys_g = sorted({r["gamma"] for r in sub0})
        keys_mu = sorted({r["true_mu"] for r in sub0})
        keys_f = sorted({r["family"] for r in sub0})
        for n in keys_n:
            for gamma in keys_g:
                for mu in keys_mu:
                    for fam in keys_f:
                        sub = [
                            r
                            for r in sub0
                            if r["n"] == n
                            and abs(r["gamma"] - gamma) < 1e-12
                            and abs(r["true_mu"] - mu) < 1e-12
                            and r["family"] == fam
                        ]
                        if not sub:
                            continue
                        if filt.get("mu") is not None and abs(mu - filt["mu"]) > 1e-12:
                            continue
                        if filt.get("family") is not None and fam != filt["family"]:
                            continue
                        out_rows.append(
                            {
                                "n": n,
                                "gamma": gamma,
                                "true_mu": mu,
                                "family": fam,
                                "n_seeds": len(sub),
                                "P_pass": float(np.mean([r["passes"] for r in sub])),
                                "mean_U": float(np.mean([r["U"] for r in sub])),
                            }
                        )
        return out_rows

    sum_fixed = summarize("fixed_mu")
    sum_bound = summarize("boundary")
    with (out / "summary_fixed_mu.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_fixed[0].keys()))
        w.writeheader()
        w.writerows(sum_fixed)
    with (out / "summary_boundary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_bound[0].keys()))
        w.writeheader()
        w.writerows(sum_bound)

    # ---- Table: fixed μ=−0.02, vary γ (THE corrected Table 13) ----
    mu_star = -0.02
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{CRR-Boot power with \emph{fixed} true mean "
        r"$\mu{=}{-}0.02$ while varying the deploy margin $\gamma$ "
        r"(pass iff $U_{\mathrm{Boot}}{<}{-}\gamma$; "
        + f"{args.n_seeds} seeds, gaussian). "
        + r"Unlike a coupled design $\mu{=}{-}\gamma{-}\delta$, this isolates "
        r"the margin: as $\gamma$ approaches $|\mu|$, power falls.}",
        r"\label{tab:gamma_power}",
        r"\begin{tabular}{l" + "c" * len(NS_POWER) + "}",
        r"\toprule",
        r"$\gamma$ & " + " & ".join(rf"$n{{=}}{n}$" for n in NS_POWER) + r" \\",
        r"\midrule",
    ]
    for gamma in GAMMAS:
        cells = [f"{gamma:g}"]
        for n in NS_POWER:
            hit = next(
                s
                for s in sum_fixed
                if s["n"] == n
                and abs(s["gamma"] - gamma) < 1e-12
                and abs(s["true_mu"] - mu_star) < 1e-12
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    (out / "gamma_power.tex").write_text(text)
    (paper / "gamma_power.tex").write_text(text)

    # secondary: μ=−0.01 fixed
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Same design as Table~\ref{tab:gamma_power} with fixed "
        r"$\mu{=}{-}0.01$.}",
        r"\label{tab:gamma_power_mu01}",
        r"\begin{tabular}{l" + "c" * len(NS_POWER) + "}",
        r"\toprule",
        r"$\gamma$ & " + " & ".join(rf"$n{{=}}{n}$" for n in NS_POWER) + r" \\",
        r"\midrule",
    ]
    for gamma in GAMMAS:
        cells = [f"{gamma:g}"]
        for n in NS_POWER:
            hit = next(
                s
                for s in sum_fixed
                if s["n"] == n
                and abs(s["gamma"] - gamma) < 1e-12
                and abs(s["true_mu"] + 0.01) < 1e-12
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out / "gamma_power_mu01.tex").write_text("\n".join(lines))
    (paper / "gamma_power_mu01.tex").write_text("\n".join(lines))

    # ---- Boundary Type-I: families × n=30,40 ----
    cap_tail = (
        r"\caption{CRR-Boot Type~I at the margin boundary $\mu{=}{-}\gamma$ "
        r"under non-Gaussian nulls at clinical-small Cert sizes "
        r"$n\in\{30,40\}$ (and $n{=}100,300$ for context; "
        + f"{args.n_seeds} seeds, "
        + rf"$\alpha{{=}}{args.alpha}$). "
        + r"Skewed nulls inflate Type~I at $n{\sim}30$; heavy tails are milder "
        r"but still above the gaussian baseline at the smallest $n$.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap_tail,
        r"\label{tab:gamma_boundary_tail}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(GAMMAS) + "}",
        r"\toprule",
        r"$n$ & family & " + " & ".join(rf"$\gamma{{=}}{g:g}$" for g in GAMMAS) + r" \\",
        r"\midrule",
    ]
    for n in NS_BOUND:
        for fam in FAMILIES:
            cells = [str(n), fam.replace("_", r"\_")]
            for gamma in GAMMAS:
                hit = next(
                    s
                    for s in sum_bound
                    if s["n"] == n
                    and s["family"] == fam
                    and abs(s["gamma"] - gamma) < 1e-12
                )
                cells.append(f"{hit['P_pass']:.3f}")
            lines.append(" & ".join(cells) + r" \\")
        if n != NS_BOUND[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    text = "\n".join(lines)
    (out / "gamma_boundary_tail.tex").write_text(text)
    (paper / "gamma_boundary_tail.tex").write_text(text)

    # Keep a compact gaussian boundary Type-I table (replace old gamma_typeI)
    cap_ti = (
        r"\caption{CRR-Boot Type~I under $\mu{=}{-}\gamma$ (gaussian; "
        + f"{args.n_seeds} seeds, "
        + rf"$\alpha{{=}}{args.alpha}$)."
        + "}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap_ti,
        r"\label{tab:gamma_typeI}",
        r"\begin{tabular}{l" + "c" * len(NS_BOUND) + "}",
        r"\toprule",
        r"$\gamma$ & " + " & ".join(rf"$n{{=}}{n}$" for n in NS_BOUND) + r" \\",
        r"\midrule",
    ]
    for gamma in GAMMAS:
        cells = [f"{gamma:g}"]
        for n in NS_BOUND:
            hit = next(
                s
                for s in sum_bound
                if s["n"] == n
                and s["family"] == "gaussian"
                and abs(s["gamma"] - gamma) < 1e-12
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    (out / "gamma_typeI.tex").write_text(text)
    (paper / "gamma_typeI.tex").write_text(text)

    # Figure: fixed μ=−0.02 power vs γ
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    ax = axes[0]
    for n, style in zip(NS_POWER, ("o-", "s--", "^-.", "d:")):
        xs, ys = [], []
        for gamma in GAMMAS:
            hit = next(
                s
                for s in sum_fixed
                if s["n"] == n
                and abs(s["gamma"] - gamma) < 1e-12
                and abs(s["true_mu"] - mu_star) < 1e-12
            )
            xs.append(gamma)
            ys.append(hit["P_pass"])
        ax.plot(xs, ys, style, label=rf"$n={n}$", ms=5)
    ax.axvline(0.02, color="#bbb", ls=":", lw=1)
    ax.set_xlabel(r"margin $\gamma$")
    ax.set_ylabel(r"$P(U_{\mathrm{Boot}}<-\gamma)$")
    ax.set_title(r"Fixed $\mu=-0.02$, vary $\gamma$")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7, title="Cert size")

    ax = axes[1]
    for fam, style in (
        ("gaussian", ("o-", "#5E81AC")),
        ("skewed", ("s--", "#D08770")),
        ("heavy_tail", ("^-.", "#BF616A")),
    ):
        xs, ys = [], []
        for n in (30, 40, 100, 300):
            # Type-I at γ=0.01 (μ=−γ)
            hit = next(
                s
                for s in sum_bound
                if s["n"] == n and s["family"] == fam and abs(s["gamma"] - 0.01) < 1e-12
            )
            xs.append(n)
            ys.append(hit["P_pass"])
        ax.plot(xs, ys, style[0], color=style[1], label=fam.replace("_", "-"), ms=5)
    ax.axhline(args.alpha, color="#888", ls=":", lw=1, label=rf"$\alpha={args.alpha}$")
    ax.set_xscale("log")
    ax.set_xticks([30, 40, 100, 300])
    ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
    ax.set_xlabel(r"Cert size $n$")
    ax.set_ylabel(r"$P(U_{\mathrm{Boot}}<-\gamma)$")
    ax.set_title(r"Boundary Type-I: $\mu=-\gamma$, $\gamma=0.01$")
    ax.set_ylim(-0.02, 0.35)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig_path = out / "gamma_fixed_mu.png"
    fig.savefig(fig_path, dpi=170)
    plt.close()
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "gamma_boundary.png").write_bytes(fig_path.read_bytes())

    (out / "summary.json").write_text(
        json.dumps(
            {
                "n_seeds": args.n_seeds,
                "fixed_mu_power": sum_fixed,
                "boundary_typeI": sum_bound,
            },
            indent=2,
        )
    )

    # prints
    print("Fixed μ=-0.02 power vs γ at n=300:")
    for gamma in GAMMAS:
        hit = next(
            s
            for s in sum_fixed
            if s["n"] == 300 and abs(s["true_mu"] + 0.02) < 1e-12 and abs(s["gamma"] - gamma) < 1e-12
        )
        print(f"  gamma={gamma:g}: {hit['P_pass']:.3f}")
    print("Boundary Type-I at n=30, gamma=0.01:")
    for fam in FAMILIES:
        hit = next(
            s
            for s in sum_bound
            if s["n"] == 30 and s["family"] == fam and abs(s["gamma"] - 0.01) < 1e-12
        )
        print(f"  {fam}: {hit['P_pass']:.3f}")
    print("Wrote", out)


if __name__ == "__main__":
    main()
