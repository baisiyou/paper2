#!/usr/bin/env python3
"""Make paper figures from outputs/summary.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    pl = summary["patient_level"]
    metrics = pl["metrics"]
    opp = pl.get("opportunity") or {}
    crr_certified = bool(pl.get("crr_certified"))
    crr_label = "CRR (Boot pass)" if crr_certified else "CRR (Boot refuse → ref)"

    order = [
        ("ref", f"Ref ({pl['ref_name']})"),
        ("stacking", "Stacking"),
        ("crr", crr_label),
        ("srr", "SRR uncapped"),
        ("O_RIC", "RIC (finite-sample)"),
        ("O_RIC_star", "RIC* proxy (finite Test)"),
        ("O3_hindsight", "O3 hindsight"),
    ]
    labels, vals = [], []
    for k, lab in order:
        if k not in metrics or not np.isfinite(metrics[k].get("nll", np.nan)):
            continue
        labels.append(lab)
        vals.append(metrics[k]["nll"])

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    colors = ["#4C566A", "#81A1C1", "#A3BE8C", "#EBCB8B", "#D08770", "#BF616A"]
    ax.barh(labels[::-1], vals[::-1], color=colors[: len(vals)][::-1])
    ax.set_xlabel("Negative log-likelihood (lower better)")
    ax.set_title("Recoverability + CRR gate (synthetic, patient-level)")
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18)
    if opp:
        note = (
            f"Δhind={opp.get('delta_hindsight', float('nan')):.3f}  "
            f"Δpop_hat={opp.get('delta_pop_hat', opp.get('delta_pop', float('nan'))):.3f}  "
            f"Δinfo={opp.get('delta_info', float('nan')):.3f}  "
            f"Δest={opp.get('delta_est', float('nan')):.3f}"
        )
        ax.text(0.01, -0.18, note, transform=ax.transAxes, fontsize=8, color="#555")
    fig.tight_layout()
    meta = {
        "source": str(OUT / "summary.json"),
        "crr_nll": float(metrics["crr"]["nll"]),
        "ref_nll": float(metrics["ref"]["nll"]),
        "stacking_nll": float(metrics["stacking"]["nll"]),
        "U_boot": float(pl.get("U_boot", float("nan"))),
        "crr_certified": crr_certified,
        "crr_label": crr_label,
    }
    (FIG / "loss_ladder.json").write_text(json.dumps(meta, indent=2))
    fig.savefig(FIG / "loss_ladder.png", dpi=160, bbox_inches="tight")
    plt.close()

    subs = pl["subgroups"][:10]
    if subs:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        mass = [s["mass"] for s in subs]
        lift = [s["lift"] for s in subs]
        opp_m = [s.get("mean_opportunity") or 0 for s in subs]
        ax.scatter(mass, lift, s=40 + 800 * np.array(opp_m), c="#5E81AC", alpha=0.85)
        for s in subs:
            ax.annotate(s["name"], (s["mass"], s["lift"]), fontsize=7, alpha=0.9)
        ax.axhline(1.0, color="#888", ls="--", lw=1)
        ax.set_xlabel("Subgroup mass")
        ax.set_ylabel("Loss lift vs global mean")
        ax.set_title("Error Opportunity Map screens (Cal)")
        fig.tight_layout()
        fig.savefig(FIG / "eom_subgroups.png", dpi=160)
        plt.close()

    leak = summary.get("admission_level_leaky") or {}
    pat_close = float(pl.get("o3_gap_closed_srr") or 0.0)
    leak_close = float(leak.get("o3_gap_closed_srr") or 0.0)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    xs = ["Patient-level", "Admission-level\n(leaky)"]
    ys = [pat_close, leak_close]
    ax.bar(xs, ys, color=["#A3BE8C", "#D08770"])
    ax.set_ylabel("Fraction of RIC gap closed (uncapped SRR)")
    ax.set_title("Leakage negative control (mechanism ablation)")
    ymax = max(0.2, max(ys) * 1.25) if ys else 1.0
    ax.set_ylim(min(0, min(ys) - 0.05), ymax)
    for i, v in enumerate(ys):
        ax.text(i, v + 0.02 * np.sign(v + 1e-9), f"{v:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "leakage_control.png", dpi=160)
    plt.close()
    print(f"Wrote figures to {FIG}")


if __name__ == "__main__":
    main()
