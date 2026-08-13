#!/usr/bin/env python3
"""JBI graphical abstract (matplotlib only; no generative AI)."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, xy, w, h, text, fc, ec="#1f2937", fs=9, weight="normal"):
    x, y = xy
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2, facecolor=fc, edgecolor=ec,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, weight=weight, color="#111827", wrap=True)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=10,
        linewidth=1.1, color="#374151",
    ))


def main():
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(6, 5.65, "When should we change a deployed clinical reference?",
            ha="center", va="center", fontsize=11, weight="bold")

    box(ax, (0.25, 3.55), 3.3, 1.55,
        "Already-trained stack\nLR / GBM / MLP\n+ calibrated reference",
        "#e5e7eb", fs=8)
    box(ax, (4.15, 3.55), 3.7, 1.55,
        "Recoverability ladder\n"
        r"$L_{\mathrm{O3}}\leq L_{\mathrm{soft}}^\star\leq L_{\mathrm{hard}}^\star\leq L_{\mathrm{ref}}$",
        "#dbeafe", fs=8)
    box(ax, (8.35, 4.35), 3.4, 0.75, "ROUTE  if  Δ_hard large", "#fecaca", fs=8)
    box(ax, (8.35, 3.45), 3.4, 0.75, "COMBINE  if  only Δ_comb", "#fde68a", fs=8)
    box(ax, (8.35, 2.55), 3.4, 0.75, "KEEP  otherwise", "#bbf7d0", fs=8)

    arrow(ax, (3.55, 4.3), (4.15, 4.3))
    arrow(ax, (7.85, 4.3), (8.35, 4.7))

    box(ax, (0.25, 0.45), 5.5, 2.55,
        "Virgin Cert screen  (primary γ = 0.01 NLL)\n"
        "Hard CRR / soft mixture-NLL: separate audits\n"
        "Pass = promote candidate for held-out evaluation\n"
        "Not a live-deployment authorization (needs prospective check)",
        "#f3f4f6", fs=8)
    box(ax, (6.15, 0.45), 5.6, 2.55,
        "Clinical action (primary protocol)\n"
        "Hard routing: KEEP on METABRIC / TCGA / I-SPY1\n"
        "Soft mixture-NLL: COMBINE METABRIC, KEEP TCGA\n"
        "100-split METABRIC: 6/100 hard Boot passes at γ=0.01",
        "#ecfeff", fs=8)
    arrow(ax, (3.0, 3.55), (3.0, 3.05))
    arrow(ax, (5.75, 1.7), (6.15, 1.7))

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT / "graphical_abstract.pdf", bbox_inches="tight")
    fig.savefig(OUT / "graphical_abstract.png", bbox_inches="tight")
    plt.close()
    print("Wrote", OUT / "graphical_abstract.pdf")


if __name__ == "__main__":
    main()
