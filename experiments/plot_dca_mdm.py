#!/usr/bin/env python3
"""Redraw METABRIC decision curves with correct treat-all/none (Platt-NPI vs Platt-GBM)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "outputs" / "mdm_ipcw_dca"


def _load_grids():
    # Prefer live JSON; fall back to tex-synced numbers
    payload = json.loads((OUT / "summary.json").read_text())
    cc = {}
    for r in payload["nb_cc_side_by_side"]:
        cc.setdefault(r["pt"], {})[r["model"]] = r
    # rebuild treat-all from first model row
    pts = sorted(cc)
    nb_all_cc = []
    nb_npi_cc = []
    nb_gbm_cc = []
    for pt in pts:
        prev = cc[pt]["npi_platt"]["prev"]
        nb_all_cc.append(prev - (1 - prev) * (pt / (1 - pt)))
        nb_npi_cc.append(cc[pt]["npi_platt"]["NB_model"])
        nb_gbm_cc.append(cc[pt]["gbm_platt"]["NB_model"])

    ipcw = {}
    for r in payload["nb_ipcw"]:
        if r["split"] != "test":
            continue
        ipcw.setdefault(r["pt"], {})[r["model"]] = r
    pts_i = sorted(ipcw)
    nb_all_i, nb_npi_i, nb_gbm_i = [], [], []
    for pt in pts_i:
        nb_all_i.append(ipcw[pt]["npi_platt"]["NB_all"])
        nb_npi_i.append(ipcw[pt]["npi_platt"]["NB_model"])
        nb_gbm_i.append(ipcw[pt]["gbm_platt"]["NB_model"])
    return (
        np.asarray(pts),
        np.asarray(nb_all_cc),
        np.asarray(nb_npi_cc),
        np.asarray(nb_gbm_cc),
        np.asarray(pts_i),
        np.asarray(nb_all_i),
        np.asarray(nb_npi_i),
        np.asarray(nb_gbm_i),
    )


def _style(ax, title):
    ax.axhline(0.0, color="0.35", lw=0.8, ls="--", label="Treat none")
    ax.set_xlabel(r"Threshold probability $p_t$")
    ax.set_ylabel("Net benefit")
    ax.set_title(title)
    ax.set_xlim(0.05, 0.40)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=8)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pts, all_cc, npi_cc, gbm_cc, pts_i, all_i, npi_i, gbm_i = _load_grids()

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    ax = axes[0]
    ax.plot(pts, all_cc, color="0.25", lw=1.6, label="Treat all")
    ax.plot(pts, npi_cc, color="#1f4e79", lw=2.0, label="Platt-NPI")
    ax.plot(pts, gbm_cc, color="#b85c38", lw=2.0, label="Platt-GBM")
    _style(ax, "Complete-case locked test")

    ax = axes[1]
    ax.plot(pts_i, all_i, color="0.25", lw=1.6, label="Treat all")
    ax.plot(pts_i, npi_i, color="#1f4e79", lw=2.0, label="Platt-NPI")
    ax.plot(pts_i, gbm_i, color="#b85c38", lw=2.0, label="Platt-GBM")
    _style(ax, "IPCW after grafting pre-horizon censored")

    fig.tight_layout()
    out = FIG / "dca_npi_platt.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "dca_clinical.png", dpi=200, bbox_inches="tight")  # replace obsolete fig
    print("Wrote", out)


if __name__ == "__main__":
    main()
