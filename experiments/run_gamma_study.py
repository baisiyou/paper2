#!/usr/bin/env python3
"""γ-margin boundary calibration + Formal-EB vs Hoeffding sharpness.

1) Boot Type-I at the *correct* boundary null μ = −γ (pass iff U < −γ).
2) Boot power at μ = −γ − δ.
3) Finite-sample gates (Hoeffding Formal, Formal-EB) under the same rule —
   check whether EB is meaningfully sharper under clipped-NLL B≈13.8.

Outputs: outputs/gamma_study/ + paper/tables + figures.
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

from srr.certify import (  # noqa: E402
    certify_from_differences,
    difference_loss_bound,
)

GAMMAS = (0.0, 0.005, 0.01, 0.02)
NS = (40, 100, 300, 500)
DELTAS = (0.0, 0.005, 0.01, 0.02)  # 0 => boundary Type-I; >0 => power
GATES = ("bootstrap", "hoeffding", "bernstein")


def sample_gauss(rng, n, mu, sigma, B):
    return np.clip(rng.normal(mu, sigma, size=n), -B, B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--out-dir", default="outputs/gamma_study")
    args = ap.parse_args()

    B = difference_loss_bound(args.eps)
    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(args.n_seeds):
        seed = 70_000 + 19 * i
        rng = np.random.default_rng(seed)
        for n in NS:
            for gamma in GAMMAS:
                for delta in DELTAS:
                    mu = -gamma - delta
                    d = sample_gauss(rng, n, mu, args.sigma, B)
                    for gate in GATES:
                        cert = certify_from_differences(
                            d,
                            alpha=args.alpha,
                            n_boot=args.n_boot if gate == "bootstrap" else 0,
                            seed=seed + n,
                            method=gate,
                            bound=B,
                            margin_gamma=gamma,
                        )
                        rows.append(
                            {
                                "seed": seed,
                                "n": n,
                                "gamma": gamma,
                                "delta": delta,
                                "true_mu": mu,
                                "gate": gate,
                                "U": cert.U,
                                "passes": int(cert.certified),
                                "B_excess": cert.B_cert,
                                "emp_mean": cert.mean_D,
                            }
                        )
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{args.n_seeds}] seeds", flush=True)

    with (out / "seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for n in NS:
        for gamma in GAMMAS:
            for delta in DELTAS:
                for gate in GATES:
                    sub = [
                        r
                        for r in rows
                        if r["n"] == n
                        and abs(r["gamma"] - gamma) < 1e-12
                        and abs(r["delta"] - delta) < 1e-12
                        and r["gate"] == gate
                    ]
                    summary.append(
                        {
                            "n": n,
                            "gamma": gamma,
                            "delta": delta,
                            "true_mu": -gamma - delta,
                            "gate": gate,
                            "n_seeds": len(sub),
                            "P_pass": float(np.mean([r["passes"] for r in sub])),
                            "mean_U": float(np.mean([r["U"] for r in sub])),
                            "role": "typeI_boundary" if delta == 0 else "power",
                        }
                    )
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    paper = ROOT / "paper" / "tables"
    paper.mkdir(parents=True, exist_ok=True)

    # Table: Boot Type-I at μ=−γ
    cap_ti = (
        r"\caption{CRR-Boot Type~I under the \emph{margin boundary null} "
        r"$\mu{=}{-}\gamma$ (pass iff $U_{\mathrm{Boot}}{<}{-}\gamma$; "
        + f"{args.n_seeds} seeds, "
        + rf"$\alpha{{=}}{args.alpha}$, gaussian $d_i$). "
        + r"Rates near $\alpha$ are consistent with nominal level at the "
        r"scientifically correct boundary for Algorithm~\ref{alg:crr}.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap_ti,
        r"\label{tab:gamma_typeI}",
        r"\begin{tabular}{l" + "c" * len(NS) + "}",
        r"\toprule",
        r"$\gamma$ & " + " & ".join(rf"$n{{=}}{n}$" for n in NS) + r" \\",
        r"\midrule",
    ]
    for gamma in GAMMAS:
        cells = [f"{gamma:g}"]
        for n in NS:
            hit = next(
                s
                for s in summary
                if s["n"] == n
                and abs(s["gamma"] - gamma) < 1e-12
                and s["delta"] == 0
                and s["gate"] == "bootstrap"
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    (out / "gamma_typeI.tex").write_text(text)
    (paper / "gamma_typeI.tex").write_text(text)

    # Table: Boot power at μ=−γ−0.01
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{CRR-Boot power at $\mu{=}{-}\gamma{-}0.01$ "
        r"(pass iff $U{<}{-}\gamma$). Larger $\gamma$ requires a deeper "
        r"negative mean to pass---the intended safety--power tradeoff.}",
        r"\label{tab:gamma_power}",
        r"\begin{tabular}{l" + "c" * len(NS) + "}",
        r"\toprule",
        r"$\gamma$ & " + " & ".join(rf"$n{{=}}{n}$" for n in NS) + r" \\",
        r"\midrule",
    ]
    for gamma in GAMMAS:
        cells = [f"{gamma:g}"]
        for n in NS:
            hit = next(
                s
                for s in summary
                if s["n"] == n
                and abs(s["gamma"] - gamma) < 1e-12
                and abs(s["delta"] - 0.01) < 1e-12
                and s["gate"] == "bootstrap"
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    (out / "gamma_power.tex").write_text(text)
    (paper / "gamma_power.tex").write_text(text)

    # Table: Formal vs EB pass rates at γ=0, μ=−0.02, n grid (sharpness check)
    cap_eb = (
        r"\caption{Finite-sample gates under clipped-NLL $B{\approx}13.8$ "
        r"($R{=}2B{\approx}27.6$): "
        r"$P(U{<}{-}\gamma)$ at true $\mu{=}{-}0.02$, $\gamma{=}0$ "
        + f"({args.n_seeds} seeds). "
        + r"Formal-EB uses Maurer--Pontil Thm.~4 "
        r"(Prop.~\ref{prop:eb}: $\ln(2/\alpha)$ and "
        r"$7R\ln(2/\alpha)/(3(n-1))$); it is valid and variance-adaptive, "
        r"but the range-linear term still yields near-zero power at clinical "
        r"$n$---so EB does \emph{not} close the safety--power frontier under "
        r"clipped NLL.}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        cap_eb,
        r"\label{tab:formal_eb_power}",
        r"\begin{tabular}{l" + "c" * len(NS) + "}",
        r"\toprule",
        r"Gate & " + " & ".join(rf"$n{{=}}{n}$" for n in NS) + r" \\",
        r"\midrule",
    ]
    for gate, lab in (
        ("bootstrap", "Boot (empirical)"),
        ("hoeffding", "Formal (Hoeffding)"),
        ("bernstein", "Formal-EB"),
    ):
        cells = [lab]
        for n in NS:
            hit = next(
                s
                for s in summary
                if s["n"] == n
                and s["gamma"] == 0.0
                and abs(s["delta"] - 0.02) < 1e-12
                and s["gate"] == gate
            )
            cells.append(f"{hit['P_pass']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    text = "\n".join(lines)
    (out / "formal_eb_power.tex").write_text(text)
    (paper / "formal_eb_power.tex").write_text(text)

    # Figure: Type-I vs γ and power vs γ at n=300
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3))
    n_star = 300
    ax = axes[0]
    for gate, style in (
        ("bootstrap", ("o-", "#5E81AC")),
        ("hoeffding", ("s--", "#BF616A")),
        ("bernstein", ("^-.", "#A3BE8C")),
    ):
        xs, ys = [], []
        for gamma in GAMMAS:
            hit = next(
                s
                for s in summary
                if s["n"] == n_star
                and abs(s["gamma"] - gamma) < 1e-12
                and s["delta"] == 0
                and s["gate"] == gate
            )
            xs.append(gamma)
            ys.append(hit["P_pass"])
        ax.plot(xs, ys, style[0], color=style[1], label=gate, ms=5)
    ax.axhline(args.alpha, color="#888", ls=":", lw=1)
    ax.set_xlabel(r"margin $\gamma$")
    ax.set_ylabel(r"$P(\mathrm{pass})$ at $\mu=-\gamma$")
    ax.set_title(rf"Boundary Type-I ($n={n_star}$)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)

    ax = axes[1]
    for gate, style in (
        ("bootstrap", ("o-", "#5E81AC")),
        ("hoeffding", ("s--", "#BF616A")),
        ("bernstein", ("^-.", "#A3BE8C")),
    ):
        xs, ys = [], []
        for gamma in GAMMAS:
            hit = next(
                s
                for s in summary
                if s["n"] == n_star
                and abs(s["gamma"] - gamma) < 1e-12
                and abs(s["delta"] - 0.01) < 1e-12
                and s["gate"] == gate
            )
            xs.append(gamma)
            ys.append(hit["P_pass"])
        ax.plot(xs, ys, style[0], color=style[1], label=gate, ms=5)
    ax.set_xlabel(r"margin $\gamma$")
    ax.set_ylabel(r"$P(\mathrm{pass})$ at $\mu=-\gamma-0.01$")
    ax.set_title(rf"Power ($n={n_star}$)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig_path = out / "gamma_boundary.png"
    fig.savefig(fig_path, dpi=170)
    plt.close()
    fig_dir = ROOT / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (fig_dir / "gamma_boundary.png").write_bytes(fig_path.read_bytes())

    (out / "summary.json").write_text(
        json.dumps(
            {
                "alpha": args.alpha,
                "n_seeds": args.n_seeds,
                "B_clip": B,
                "summary": summary,
                "note": (
                    "Boot Type-I at μ=−γ; Formal/EB valid but power-starved under B≈13.8."
                ),
            },
            indent=2,
        )
    )
    # quick print
    for gamma in (0.0, 0.01):
        b = next(
            s
            for s in summary
            if s["n"] == 300 and abs(s["gamma"] - gamma) < 1e-12 and s["delta"] == 0 and s["gate"] == "bootstrap"
        )
        print(f"Boot TypeI n=300 gamma={gamma}: {b['P_pass']:.3f}")
    eb = next(
        s
        for s in summary
        if s["n"] == 500 and s["gamma"] == 0 and abs(s["delta"] - 0.02) < 1e-12 and s["gate"] == "bernstein"
    )
    hf = next(
        s
        for s in summary
        if s["n"] == 500 and s["gamma"] == 0 and abs(s["delta"] - 0.02) < 1e-12 and s["gate"] == "hoeffding"
    )
    print(f"At n=500 mu=-0.02: Hoeffding P={hf['P_pass']:.3f} EB P={eb['P_pass']:.3f}")
    print("Wrote", out)


if __name__ == "__main__":
    main()
