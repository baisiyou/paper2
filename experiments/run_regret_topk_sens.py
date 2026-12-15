#!/usr/bin/env python3
"""Top-k / tail sensitivity of locked METABRIC certificate regret.

Reads outputs/canonical/cert_d_metabric.npy and writes:
  - paper/tables/regret_topk_sens.tex
  - outputs/canonical/regret_topk_sens.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D_PATH = ROOT / "outputs" / "canonical" / "cert_d_metabric.npy"
OUT_TEX = ROOT / "paper" / "tables" / "regret_topk_sens.tex"
OUT_JSON = ROOT / "outputs" / "canonical" / "regret_topk_sens.json"


def boot_u(x: np.ndarray, *, B: int = 2000, alpha: float = 0.05, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.empty(B)
    for b in range(B):
        means[b] = x[rng.integers(0, n, n)].mean()
    return float(np.quantile(means, 1.0 - alpha))


def summarize(x: np.ndarray, label: str) -> dict:
    x = np.asarray(x, dtype=float)
    return {
        "label": label,
        "n": int(len(x)),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "frac_router_better": float(np.mean(x < 0)),
        "frac_ref_better": float(np.mean(x > 0)),
        "U_boot": boot_u(x),
        "max_abs": float(np.max(np.abs(x))),
        "min": float(x.min()),
        "max": float(x.max()),
        "refuse_gamma_0p01": bool(boot_u(x) >= -0.01),
    }


def main() -> None:
    d = np.load(D_PATH).astype(float).ravel()
    rows = [summarize(d, "all")]
    order_neg = np.argsort(d)  # most negative first (router much better)
    for k in (1, 3, 5):
        rows.append(summarize(np.delete(d, order_neg[:k]), f"drop_top{k}_neg"))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(rows, indent=2))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Sensitivity of locked METABRIC certificate paired regret "
        r"$d_i=\ell_{\pi}-\ell_{\mathrm{ref}}$ after removing the most negative "
        r"(router-favoring) extremes. Median $d_i=0$; only ${\approx}10\%$ of cases "
        r"favor routing. Dropping the single $d_i=-12.4$ case flips the mean from "
        r"$-0.031$ to $+0.007$ and keeps the bootstrap gate refusing at "
        r"$\gamma=0.01$.}",
        r"\label{tab:regret_topk_sens}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Subset & $n$ & mean $d$ & median & $P(d{<}0)$ & $U_{\mathrm{Boot}}$ \\",
        r"\midrule",
    ]
    for r in rows:
        lab = str(r["label"]).replace("_", r"\_")
        lines.append(
            f"{lab} & {r['n']} & "
            f"{r['mean']:.3f} & {r['median']:.3f} & {r['frac_router_better']:.3f} & "
            f"{r['U_boot']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    OUT_TEX.write_text("\n".join(lines))
    print(OUT_TEX)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
