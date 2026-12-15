#!/usr/bin/env python3
"""Gate OC under Normal vs rare clipped-extreme contamination.

The METABRIC router certificate is driven by ε-clipping extremes (min d≈−13).
The main-text Normal OC (σ≈0.30) does not generate that failure mode. This
script reports authorize rates at the paper's operating point under:
  (i)  Normal(μ, σ²) with σ=0.367 (Table 2 empirical)
  (ii) Normal with rare replacement by a clipped extreme ≈ −log(ε)
and writes a small Supplement table + JSON artifact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.certify import certify_from_differences  # noqa: E402

OUT = ROOT / "outputs" / "gate_sim_clipped_extremes"
PAPER = ROOT / "paper" / "tables"
SEED = 7
N_MC = 400
N_BOOT = 300
N = 330
GAMMA = 0.01
SIGMA_TABLE2 = 0.367
SIGMA_PLAN = 0.30
EPS = 1e-6
SPIKE = float(-np.log(EPS))  # ≈13.8155, matches clipped-NLL bound scale


def authorize(d: np.ndarray, gamma: float = GAMMA, seed: int = 0) -> tuple[bool, float]:
    res = certify_from_differences(
        d, alpha=0.05, n_boot=N_BOOT, seed=seed, method="bootstrap", margin_gamma=gamma
    )
    return bool(res.U < -gamma), float(res.U)


def rate(gen, mu: float, label: str) -> dict:
    auth = 0
    us = []
    for r in range(N_MC):
        rng = np.random.default_rng(SEED * 10_000 + r)
        d = gen(rng, mu)
        ok, U = authorize(d, seed=SEED + r)
        auth += int(ok)
        us.append(U)
    return {
        "law": label,
        "mu": mu,
        "n": N,
        "gamma": GAMMA,
        "n_mc": N_MC,
        "P_authorize": auth / N_MC,
        "mean_U": float(np.mean(us)),
        "p50_U": float(np.median(us)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def normal(sigma):
        return lambda rng, mu: rng.normal(mu, sigma, size=N)

    def spike_mix(sigma, p_neg=2 / 327, p_pos=0.0, spike=SPIKE):
        # Default one-sided (METABRIC-like): rare challenger-favoring clipped extremes only.
        # Optional p_pos>0 adds symmetric opposite-sign spikes (mean-preserving if p_neg=p_pos).
        def gen(rng, mu):
            d = rng.normal(mu, sigma, size=N)
            u = rng.random(N)
            d[u < p_neg] = -spike
            if p_pos > 0:
                d[(u >= p_neg) & (u < p_neg + p_pos)] = spike
            return d

        return gen

    mus = [0.0, -GAMMA, -0.012, -0.084]
    for mu in mus:
        rows.append(rate(normal(SIGMA_PLAN), mu, f"Normal σ={SIGMA_PLAN}"))
        rows.append(rate(normal(SIGMA_TABLE2), mu, f"Normal σ={SIGMA_TABLE2}"))
        rows.append(
            rate(
                spike_mix(SIGMA_TABLE2, p_neg=2 / 327, p_pos=0.0),
                mu,
                f"Normal σ={SIGMA_TABLE2} + one-sided −B spikes (p≈{2/327:.4f})",
            )
        )
        rows.append(
            rate(
                spike_mix(SIGMA_TABLE2, p_neg=2 / 327, p_pos=2 / 327),
                mu,
                f"Normal σ={SIGMA_TABLE2} + symmetric ±B spikes (p≈{2/327:.4f} each)",
            )
        )
        print(f"done mu={mu}", flush=True)

    payload = {
        "note": "Clipped-extreme gate OC; does not replace main-text Normal figure.",
        "spike_value": SPIKE,
        "eps": EPS,
        "rows": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    # Compact table for Supplement
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Post hoc gate operating-characteristic sensitivity to rare",
        r"clipped extremes (the METABRIC failure mode). Authorize iff",
        r"$U_{\mathrm{Boot}}{<}{-}\gamma$ with $\gamma{=}0.01$, $n{=}330$,",
        f"$B{{=}}{N_BOOT}$, ${N_MC}$ Monte Carlo replicates. Spike magnitude",
        f"$B_{{\\mathrm{{clip}}}}{{=}}{{-}}\\log\\varepsilon\\approx{SPIKE:.1f}$ at rate",
        r"${\approx}2/327$. The Normal column with $\sigma{=}0.367$ matches",
        r"Table~\ref{tab:n_plan}; $\sigma{=}0.30$ is the rounded main-text planning",
        r"value. These laws are not fitted to METABRIC $d_i$.}",
        r"\label{tab:gate_sim_clipped}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Law / $\mu$ & $P$(authorize) & median $U$ \\",
        r"\midrule",
    ]
    for row in rows:
        mu = row["mu"]
        lines.append(
            f"{row['law']}; $\\mu={mu:+.3f}$ & "
            f"{row['P_authorize']:.3f} & ${row['p50_U']:+.3f}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r""]
    (PAPER / "gate_sim_clipped.tex").write_text("\n".join(lines))
    print("wrote", OUT / "summary.json")
    print("wrote", PAPER / "gate_sim_clipped.tex")
    for row in rows:
        print(row["law"], "mu", row["mu"], "P", round(row["P_authorize"], 3), "medU", round(row["p50_U"], 3))


if __name__ == "__main__":
    main()
