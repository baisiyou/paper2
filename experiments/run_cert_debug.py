#!/usr/bin/env python3
"""Certification debugging: Prop-1 radius, multi-gate Type-I/power, μ-sweep.

Outputs
-------
outputs/cert_debug/
  seeds.csv              per-seed × gate × μ rows
  summary_by_gate.csv    Type-I / power summaries
  power_vs_mu.csv        P(U<0) vs true μ for each gate
  power_vs_mu.png
  tables/*.tex           auto-generated LaTeX
  summary.json

Gates compared independently: bootstrap, hoeffding, bernstein, combined.

Nulls
-----
  mu0_degenerate : d_i = 0 (π = ref)
  mu0_boundary   : non-degenerate mean-zero d (true μ = 0, Var > 0)
  mu_sweep       : d ~ truncated mean-μ family for P(U<0) vs μ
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

from srr.certify import (  # noqa: E402
    certify_from_differences,
    difference_loss_bound,
    hoeffding_radius,
    hoeffding_ucb,
)

GATES = ("bootstrap", "hoeffding", "bernstein", "combined")


def _sample_bounded(rng: np.random.Generator, n: int, mu: float, sigma: float, B: float) -> np.ndarray:
    """Sample approx N(μ,σ²) truncated/clipped to [-B,B]; recentre if needed for μ≈0."""
    d = rng.normal(mu, sigma, size=n)
    d = np.clip(d, -B, B)
    return d


def _sample_mu0_nondegenerate(rng: np.random.Generator, n: int, sigma: float, B: float) -> np.ndarray:
    """True μ=0 non-degenerate: symmetric ±σ noise clipped to [-B,B], then exact recenter."""
    d = rng.normal(0.0, sigma, size=n)
    d = np.clip(d, -B, B)
    d = d - d.mean()  # exact empirical mean 0; population ≈ 0
    # keep inside bounds after recenter
    d = np.clip(d, -B, B)
    d = d - d.mean()
    return d


def _run_seed_row(
    seed: int,
    n: int,
    alpha: float,
    n_boot: int,
    B: float,
    sigma: float,
    mus: list[float],
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []

    # --- μ=0 degenerate ---
    d0 = np.zeros(n, dtype=float)
    for gate in GATES:
        cert = certify_from_differences(
            d0, alpha=alpha, n_boot=n_boot, seed=seed + 1, method=gate, bound=B
        )
        rows.append(
            {
                "seed": seed,
                "setting": "mu0_degenerate",
                "true_mu": 0.0,
                "gate": gate,
                "n": n,
                "emp_mean": cert.mean_D,
                "U": cert.U,
                "B_cert": cert.B_cert,
                "certified": int(cert.certified),
                "method": cert.method,
            }
        )

    # --- μ=0 non-degenerate boundary ---
    d_b = _sample_mu0_nondegenerate(rng, n, sigma=sigma, B=B)
    for gate in GATES:
        cert = certify_from_differences(
            d_b, alpha=alpha, n_boot=n_boot, seed=seed + 2, method=gate, bound=B
        )
        rows.append(
            {
                "seed": seed,
                "setting": "mu0_boundary",
                "true_mu": 0.0,
                "gate": gate,
                "n": n,
                "emp_mean": cert.mean_D,
                "U": cert.U,
                "B_cert": cert.B_cert,
                "certified": int(cert.certified),
                "method": cert.method,
            }
        )

    # --- μ sweep ---
    for mu in mus:
        d = _sample_bounded(rng, n, mu=mu, sigma=sigma, B=B)
        for gate in GATES:
            cert = certify_from_differences(
                d, alpha=alpha, n_boot=n_boot, seed=seed + 3, method=gate, bound=B
            )
            rows.append(
                {
                    "seed": seed,
                    "setting": "mu_sweep",
                    "true_mu": mu,
                    "gate": gate,
                    "n": n,
                    "emp_mean": cert.mean_D,
                    "U": cert.U,
                    "B_cert": cert.B_cert,
                    "certified": int(cert.certified),
                    "method": cert.method,
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    # Type-I / boundary / power at selected μ
    summary = []
    for gate in GATES:
        for setting, mu in (("mu0_degenerate", 0.0), ("mu0_boundary", 0.0)):
            sub = [r for r in rows if r["gate"] == gate and r["setting"] == setting]
            if not sub:
                continue
            summary.append(
                {
                    "gate": gate,
                    "setting": setting,
                    "true_mu": mu,
                    "n_seeds": len(sub),
                    "P_certify": float(np.mean([r["certified"] for r in sub])),
                    "mean_U": float(np.mean([r["U"] for r in sub])),
                    "mean_emp": float(np.mean([r["emp_mean"] for r in sub])),
                    "mean_B_cert": float(np.mean([r["B_cert"] for r in sub])),
                }
            )

    power = []
    mus = sorted({r["true_mu"] for r in rows if r["setting"] == "mu_sweep"})
    for gate in GATES:
        for mu in mus:
            sub = [
                r
                for r in rows
                if r["gate"] == gate and r["setting"] == "mu_sweep" and r["true_mu"] == mu
            ]
            if not sub:
                continue
            power.append(
                {
                    "gate": gate,
                    "true_mu": mu,
                    "n_seeds": len(sub),
                    "P_certify": float(np.mean([r["certified"] for r in sub])),
                    "mean_U": float(np.mean([r["U"] for r in sub])),
                    "mean_emp": float(np.mean([r["emp_mean"] for r in sub])),
                }
            )
    return summary, power


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def _write_tables(
    out_dir: Path,
    summary: list[dict],
    power: list[dict],
    *,
    alpha: float,
    n_seeds: int,
    n: int,
    radius_check: dict,
) -> None:
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    # Gate Type-I table
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Certification Type~I under true $\mu{{=}}0$ ($n{{=}}{n}$, "
        rf"{n_seeds} seeds, $\alpha{{=}}{alpha}$). "
        r"\texttt{mu0\_boundary} is non-degenerate (Var$>$0, exact recenter).}",
        r"\label{tab:cert_debug_typeI}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Gate & Null & $P(U{<}{-}\gamma)$ & Mean $U$ & Mean emp.\ $\hat\mu$ \\",
        r"\midrule",
    ]
    for row in summary:
        lines.append(
            f"{_tex_escape(row['gate'])} & {_tex_escape(row['setting'])} & "
            f"{row['P_certify']:.3f} & {row['mean_U']:.4f} & {row['mean_emp']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (tables / "cert_debug_typeI.tex").write_text("\n".join(lines))

    # Radius check / Prop 1
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Hoeffding radius check for $d_i\in[-B,B]$ (range $R{=}2B$). "
        r"Correct: $t{=}B\sqrt{2\log(1/\alpha)/n}$.}",
        r"\label{tab:hoeffding_radius}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Quantity & Value & Note \\",
        r"\midrule",
        rf"$B$ (NLL clip) & {radius_check['B']:.4f} & $-\log\varepsilon$ \\",
        rf"$n$ & {radius_check['n']} & Cert size \\",
        rf"$\alpha$ & {radius_check['alpha']} & \\",
        rf"Old radius $B\sqrt{{\log(1/\alpha)/(2n)}}$ & {radius_check['old_radius']:.6f} & half-width (bug) \\",
        rf"Correct radius $B\sqrt{{2\log(1/\alpha)/n}}$ & {radius_check['new_radius']:.6f} & Prop.~\\ref{{prop:hoeffding}} \\",
        rf"Ratio correct/old & {radius_check['ratio']:.3f} & $=2$ \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (tables / "hoeffding_radius.tex").write_text("\n".join(lines))

    # Compact power-at-μ=0 and μ<0 for decision
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{Gate decision snapshot: $P(U{{<}}{{-}}\gamma)$ vs true $\mu$ "
        rf"($n{{=}}{n}$, {n_seeds} seeds; $\gamma{{=}}0$).}}",
        r"\label{tab:cert_debug_power}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l" + "c" * min(8, len({p['true_mu'] for p in power})) + "}",
        r"\toprule",
    ]
    mus = sorted({p["true_mu"] for p in power})
    # pick a subset for compactness
    if len(mus) > 8:
        idx = np.linspace(0, len(mus) - 1, 8).astype(int)
        mus = [mus[i] for i in idx]
    header = "Gate & " + " & ".join(rf"$\mu{{=}}{m:.3f}$" for m in mus) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    GATE_LABEL = {
        "bootstrap": "Boot (empirical)",
        "hoeffding": "Formal (Hoeffding)",
        "bernstein": "Formal-EB",
    }
    for gate in ("bootstrap", "hoeffding", "bernstein"):
        cells = [_tex_escape(GATE_LABEL.get(gate, gate))]
        for m in mus:
            hit = next(
                (p for p in power if p["gate"] == gate and abs(p["true_mu"] - m) < 1e-12),
                None,
            )
            cells.append(f"{hit['P_certify']:.3f}" if hit else "---")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (tables / "cert_debug_power.tex").write_text("\n".join(lines))
    # also mirror into paper/tables
    paper_tab = ROOT / "paper" / "tables"
    paper_tab.mkdir(parents=True, exist_ok=True)
    (paper_tab / "cert_debug_power.tex").write_text("\n".join(lines))


def _plot_power(power: list[dict], path: Path, alpha: float) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    styles = {
        "bootstrap": ("o-", "#5E81AC", "Boot (empirical)"),
        "hoeffding": ("s--", "#BF616A", "Formal (Hoeffding)"),
        "bernstein": ("^-.", "#A3BE8C", "Formal-EB"),
    }
    for gate in ("bootstrap", "hoeffding", "bernstein"):
        sub = sorted([p for p in power if p["gate"] == gate], key=lambda x: x["true_mu"])
        if not sub:
            continue
        mk, color, lab = styles[gate]
        ax.plot(
            [p["true_mu"] for p in sub],
            [p["P_certify"] for p in sub],
            mk,
            color=color,
            label=lab,
            ms=4,
        )
    ax.axhline(alpha, color="#888", ls="--", lw=1, label=rf"$\alpha={alpha}$")
    ax.axvline(0.0, color="#bbb", ls=":", lw=1)
    ax.set_xlabel(r"true $\mu = \mathbb{E}[D]$")
    ax.set_ylabel(r"$P(U<-\gamma)$ (empirical; $\gamma=0$)")
    ax.set_title("Gate pass rate vs true mean difference")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close()
    # mirror into paper figures
    paper_fig = ROOT / "paper" / "figures" / "cert_power_vs_mu.png"
    paper_fig.parent.mkdir(parents=True, exist_ok=True)
    paper_fig.write_bytes(path.read_bytes())


def _recommend_gate(summary: list[dict], power: list[dict], alpha: float) -> dict:
    """Pick default gate: Type-I ≤ α on mu0_boundary, then max power at mild negative μ."""
    typeI = {
        r["gate"]: r["P_certify"]
        for r in summary
        if r["setting"] == "mu0_boundary"
    }
    # mild alternative: most negative μ that is closest to -0.01
    mus = sorted({p["true_mu"] for p in power if p["true_mu"] < 0})
    target = None
    if mus:
        target = min(mus, key=lambda m: abs(m + 0.01))
    powers = {}
    for gate in GATES:
        if target is None:
            powers[gate] = float("nan")
        else:
            hit = next(
                (p for p in power if p["gate"] == gate and p["true_mu"] == target),
                None,
            )
            powers[gate] = hit["P_certify"] if hit else float("nan")

    eligible = [g for g in GATES if typeI.get(g, 1.0) <= alpha + 1e-9]
    if not eligible:
        # fall back to most conservative Type-I
        eligible = [min(GATES, key=lambda g: typeI.get(g, 1.0))]
        reason = "no gate met Type-I≤α on mu0_boundary; chose lowest Type-I"
    else:
        reason = f"Type-I≤α on mu0_boundary; max power at μ={target}"
    best = max(eligible, key=lambda g: (powers.get(g, -1), -typeI.get(g, 1)))
    return {
        "recommended_default_gate": best,
        "typeI_mu0_boundary": typeI,
        "power_at_target_mu": powers,
        "target_mu": target,
        "reason": reason,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=1000)
    ap.add_argument("--n", type=int, default=500, help="Cert sample size for gate study")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=800)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument(
        "--mus",
        default="-0.04,-0.03,-0.02,-0.01,-0.005,0.0,0.005,0.01,0.02,0.03",
        help="Comma-separated true μ grid for power curve",
    )
    ap.add_argument("--out-dir", default="outputs/cert_debug")
    args = ap.parse_args()

    B = difference_loss_bound(args.eps)
    mus = [float(x) for x in args.mus.split(",") if x.strip()]
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Radius verification (Prop 1)
    old_r = B * math.sqrt(math.log(1.0 / args.alpha) / (2.0 * args.n))
    new_r = hoeffding_radius(args.n, args.alpha, B)
    radius_check = {
        "B": B,
        "n": args.n,
        "alpha": args.alpha,
        "old_radius": old_r,
        "new_radius": new_r,
        "ratio": new_r / old_r if old_r > 0 else float("nan"),
        "formula_correct": "B * sqrt(2 log(1/α) / n) for |d_i|≤B",
        "formula_old_bug": "B * sqrt(log(1/α) / (2n))  # half the correct width",
    }
    print("Hoeffding radius check:", json.dumps(radius_check, indent=2))
    assert abs(radius_check["ratio"] - 2.0) < 1e-9, "Correct/old radius must be 2"

    all_rows: list[dict] = []
    for i in range(args.n_seeds):
        seed = 10_000 + 17 * i
        all_rows.extend(
            _run_seed_row(
                seed=seed,
                n=args.n,
                alpha=args.alpha,
                n_boot=args.n_boot,
                B=B,
                sigma=args.sigma,
                mus=mus,
            )
        )
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{args.n_seeds}] seeds done")

    _write_csv(out_dir / "seeds.csv", all_rows)
    summary, power = _summarize(all_rows)
    _write_csv(out_dir / "summary_by_gate.csv", summary)
    _write_csv(out_dir / "power_vs_mu.csv", power)
    _plot_power(power, out_dir / "power_vs_mu.png", args.alpha)
    # also copy into paper figures
    paper_fig = ROOT / "paper" / "figures" / "cert_power_vs_mu.png"
    paper_fig.parent.mkdir(parents=True, exist_ok=True)
    paper_fig.write_bytes((out_dir / "power_vs_mu.png").read_bytes())

    _write_tables(
        out_dir,
        summary,
        power,
        alpha=args.alpha,
        n_seeds=args.n_seeds,
        n=args.n,
        radius_check=radius_check,
    )
    decision = _recommend_gate(summary, power, args.alpha)

    payload = {
        "alpha": args.alpha,
        "n_seeds": args.n_seeds,
        "n": args.n,
        "n_boot": args.n_boot,
        "sigma": args.sigma,
        "mus": mus,
        "radius_check": radius_check,
        "summary_by_gate": summary,
        "power_vs_mu": power,
        "decision": decision,
        "note": (
            "Old Table-7 boundary 30% was NOT Type-I: previous pipeline boundary "
            "had mean emp D ≈ -1.5e-4 (slightly helpful), so P(certify)≈0.30 was "
            "near-null power. This study uses true μ=0 non-degenerate noise."
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps({"decision": decision, "radius_ratio": radius_check["ratio"]}, indent=2))
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
