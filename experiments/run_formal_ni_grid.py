#!/usr/bin/env python3
"""Formal superiority / NI grid: (NLL, Brier) x (Hoeffding, EB) on canonical cert_d.

Clinical rows use locked summaries (outputs/*/summary.json).
Simulation block at n=327 illustrates Brier Formal-EB NI power vs clipped NLL.

Writes paper/tables/formal_ni_grid.tex and outputs/formal_ni_grid/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.canonical_io import cert_scalars, load_cert_d, load_patient_level  # noqa: E402
from srr.certify import (  # noqa: E402
    betting_ucb,
    certify_from_differences,
    clt_ucb,
    difference_brier_bound,
    difference_loss_bound,
    formal_eb_noninferiority,
    formal_noninferiority,
    formal_superiority,
)

GAMMA_SUP = 0.01
GAMMA_HARM = 0.01
COHORTS = ("METABRIC", "TCGA-BRCA")
LOSSES = (
    ("nll", difference_loss_bound(1e-6)),
    ("brier", difference_brier_bound()),
)


def _clinical_rows() -> list[dict]:
    rows = []
    for label in COHORTS:
        pl = load_patient_level(label)
        scal = cert_scalars(pl)
        for loss_name, bound in LOSSES:
            d = load_cert_d(label, kind=loss_name)
            if d is None:
                continue
            boot = certify_from_differences(
                d,
                alpha=0.05,
                n_boot=400,
                seed=7,
                method="bootstrap",
                bound=bound,
                margin_gamma=GAMMA_SUP,
            )
            sup_h = formal_superiority(d, gamma=GAMMA_SUP, bound=bound, gate="hoeffding")
            sup_e = formal_superiority(d, gamma=GAMMA_SUP, bound=bound, gate="eb")
            ni_h = formal_noninferiority(d, gamma_harm=GAMMA_HARM, bound=bound)
            ni_e = formal_eb_noninferiority(d, gamma_harm=GAMMA_HARM, bound=bound)
            u_bet = betting_ucb(d, alpha=0.05, bound=bound)
            u_clt = clt_ucb(d, alpha=0.05)
            u_boot = float(pl["U_boot"]) if loss_name == "nll" else boot.U
            u_formal = float(pl["U_formal"]) if loss_name == "nll" else sup_h["U"]
            rows.append(
                {
                    "cohort": label,
                    "loss": loss_name,
                    "B": bound,
                    "n": int(len(d)),
                    "mean_D": float(np.mean(d)),
                    "U_boot": u_boot,
                    "boot_pass": bool(u_boot < -GAMMA_SUP) if loss_name == "nll" else boot.certified,
                    "U_formal": u_formal,
                    "U_eb": sup_e["U"],
                    "sup_hoeff": bool(u_formal < -GAMMA_SUP) if loss_name == "nll" else sup_h["passes"],
                    "sup_eb": sup_e["passes"],
                    "ni_hoeff": ni_h["passes"],
                    "ni_eb": ni_e["passes"],
                    "ni_betting": bool(u_bet < GAMMA_HARM),
                    "U_betting": u_bet,
                    "U_clt": u_clt,
                    "ref_name": scal["ref_name"],
                }
            )
    return rows


def _simulate_n327(*, n_seeds: int, n: int = 327) -> list[dict]:
    """Simulation at METABRIC Cert size: gaussian_clip d_i, gamma_harm=0.01."""
    sigma, alpha = 0.05, 0.05
    mus = (0.0, 0.01, -0.01, -0.02, -0.05)
    rows = []
    for loss_name, bound in LOSSES:
        for mu in mus:
            passes_h = passes_e = 0
            for s in range(n_seeds):
                rng = np.random.default_rng(120_000 + s + int(abs(mu) * 1e4))
                d = np.clip(rng.normal(mu, sigma, size=n), -bound, bound)
                passes_h += int(
                    formal_noninferiority(d, gamma_harm=GAMMA_HARM, bound=bound)["passes"]
                )
                passes_e += int(
                    formal_eb_noninferiority(d, gamma_harm=GAMMA_HARM, bound=bound)["passes"]
                )
            rows.append(
                {
                    "loss": loss_name,
                    "mu": mu,
                    "n": n,
                    "P_ni_hoeff": passes_h / n_seeds,
                    "P_ni_eb": passes_e / n_seeds,
                    "role": "null" if mu >= 0.0 else "alt",
                }
            )
    return rows


def _tex_clinical(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Formal superiority ($U{<}{-}\gamma$, $\gamma{=}0.01$) and non-inferiority "
        r"harm control ($U{<}\gamma_{\mathrm{harm}}$, $\gamma_{\mathrm{harm}}{=}0.01$) on "
        r"canonical virgin Cert $d_i$, clipped NLL ($B{\approx}13.8$) vs.\ Brier ($B{=}1$). "
        r"Boot column uses CRR-Boot at the same margin (NLL row synced to "
        r"Table~\ref{tab:clinical_cert}). Only finite-sample Formal / Formal-EB gates; "
        r"Boot is empirical.}",
        r"\label{tab:formal_ni_grid}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrccccccc}",
        r"\toprule",
        r"Cohort & Loss & $n$ & $B$ & $\bar D$ & $U_{\mathrm{Boot}}$ & $U_{\mathrm{Hoeff}}$ & "
        r"$U_{\mathrm{EB}}$ & Boot & Sup.\ Hoeff & Sup.\ EB & NI Hoeff & NI EB \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['cohort']} & {r['loss']} & {r['n']} & {r['B']:.1f} & {r['mean_D']:.3f} & "
            f"{r['U_boot']:.3f} & {r['U_formal']:.3f} & {r['U_eb']:.3f} & "
            f"{'Y' if r['boot_pass'] else 'N'} & "
            f"{'Y' if r['sup_hoeff'] else 'N'} & {'Y' if r['sup_eb'] else 'N'} & "
            f"{'Y' if r['ni_hoeff'] else 'N'} & {'Y' if r['ni_eb'] else 'N'} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_sim(sim_rows: list[dict], *, n_seeds: int) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{Formal NI simulation at $n{{=}}327$ (METABRIC Cert size): "
        rf"$P(U{{<}}\gamma_{{\mathrm{{harm}}}})$ with $\gamma_{{\mathrm{{harm}}}}{{=}}0.01$, "
        rf"$\alpha{{=}}0.05$, clipped $\mathcal{{N}}(\mu,0.05^2)$ ({n_seeds} seeds). "
        r"Brier Formal-EB can pass at moderate negative $\mu$ where clipped-NLL Hoeffding "
        r"cannot.}",
        r"\label{tab:formal_ni_grid_sim}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Loss & $\mu$ & $P_{\mathrm{NI}}^{\mathrm{Hoeff}}$ & $P_{\mathrm{NI}}^{\mathrm{EB}}$ & Role \\",
        r"\midrule",
    ]
    for r in sim_rows:
        lines.append(
            f"{r['loss']} & {r['mu']:+.2f} & {r['P_ni_hoeff']:.3f} & "
            f"{r['P_ni_eb']:.3f} & {r['role']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_brier_cert_clinical(rows: list[dict]) -> str:
    """Regenerate brier_cert_clinical from canonical cert_d vectors."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Certification under clipped NLL ($B{\approx}13.8$) vs.\ Brier "
        r"($B{=}1$) on the same canonical virgin Cert differences (Table~\ref{tab:run_manifest}). "
        r"Boot: pass iff $U_{\mathrm{Boot}}{<}{-}\gamma$ with $\gamma{=}0.01$. "
        r"Formal/EB: Hoeffding and Maurer--Pontil superiority UCBs ($\gamma{=}0.01$ margin).}",
        r"\label{tab:brier_cert_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort & Loss & $B$ & $\bar D$ & $U_{\mathrm{Boot}}$ & Boot & "
        r"$U_{\mathrm{Formal}}$ & Formal & $U_{\mathrm{EB}}$ \\",
        r"\midrule",
    ]
    by_cohort: dict[str, list[dict]] = {}
    for r in rows:
        by_cohort.setdefault(r["cohort"], []).append(r)
    for cohort, crows in by_cohort.items():
        for i, r in enumerate(crows):
            sup_h = r["sup_hoeff"]
            lines.append(
                f"{cohort if i == 0 else ''} & {r['loss']} & {r['B']:.3f} & {r['mean_D']:.3f} & "
                f"{r['U_boot']:.3f} & {'PASS' if r['boot_pass'] else 'FAIL'} & "
                f"{r['U_formal']:.3f} & {'PASS' if sup_h else 'FAIL'} & {r['U_eb']:.3f} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_betting_clinical(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Betting-based vs.\ CLT vs.\ Hoeffding/EB on canonical Cert $d_i$ "
        r"(Brier rows; $\gamma_{\mathrm{harm}}{=}0.01$ NI). Betting UCB follows "
        r"Waudby--Smith--Ramdas; CLT is diagnostic only.}",
        r"\label{tab:betting_cert_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Cohort & Loss & $\bar D$ & $U_{\mathrm{Hoeff}}$ & $U_{\mathrm{EB}}$ & "
        r"$U_{\mathrm{Bet}}$ & $U_{\mathrm{CLT}}$ & NI Hoeff & NI Bet. \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['cohort']} & {r['loss']} & {r['mean_D']:.3f} & {r['U_formal']:.3f} & "
            f"{r['U_eb']:.3f} & {r['U_betting']:.3f} & {r['U_clt']:.3f} & "
            f"{'Y' if r['ni_hoeff'] else 'N'} & {'Y' if r['ni_betting'] else 'N'} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=400)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "formal_ni_grid")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper = ROOT / "paper" / "tables"

    clinical = _clinical_rows()
    sim = _simulate_n327(n_seeds=args.n_seeds)
    payload = {"clinical": clinical, "simulation_n327": sim, "gamma_sup": GAMMA_SUP, "gamma_harm": GAMMA_HARM}
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2))

    tex = _tex_clinical(clinical) + _tex_sim(sim, n_seeds=args.n_seeds)
    tex += _tex_betting_clinical(clinical)
    (args.out_dir / "formal_ni_grid.tex").write_text(tex)
    (paper / "formal_ni_grid.tex").write_text(tex)
    (paper / "betting_cert_clinical.tex").write_text(_tex_betting_clinical(clinical))
    (paper / "brier_cert_clinical.tex").write_text(_tex_brier_cert_clinical(clinical))
    print("Wrote", paper / "formal_ni_grid.tex", paper / "brier_cert_clinical.tex")


if __name__ == "__main__":
    main()
