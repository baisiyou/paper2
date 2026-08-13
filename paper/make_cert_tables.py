#!/usr/bin/env python3
"""Fill clinical_cert.tex + d_diagnostics.tex + clipping_sens.tex from summary.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "tables"


def fmt(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and x != x):
            return "---"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "---"


def load_pl(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())["patient_level"]


def mean_d_for_display(pl: dict):
    d = pl.get("d_diagnostics") or {}
    if d.get("mean_definition"):
        return d.get("mean"), d.get("mean_definition")
    boot = pl.get("certification") or {}
    return boot.get("mean_D"), boot.get(
        "mean_D_definition", "patient-mean of Cert $d_i=L_\\pi-L_{\\mathrm{ref}}$"
    )


def ueb_from_moments(mean, std, n, B, alpha=0.05):
    """Maurer–Pontil Thm.~4 UCB from Cert moments (Prop.~ref{prop:eb})."""
    import math

    if mean is None or std is None or n is None or int(n) <= 1:
        return None
    n = int(n)
    v = float(std) ** 2
    log2a = math.log(2.0 / alpha)
    R = 2.0 * float(B)
    return float(mean) + math.sqrt(2.0 * v * log2a / n) + (7.0 * R * log2a) / (
        3.0 * (n - 1)
    )


def U_eb_for_cohort(name: str, pl: dict, summary_path: Path | None = None):
    """Corrected Formal-EB UCB; recompute from diagnostics (not stale U_components)."""
    if name == "I-SPY1" and summary_path is not None and summary_path.exists():
        raw = json.loads(summary_path.read_text())
        folds = raw.get("folds") or []
        vals = []
        for f in folds:
            d = f.get("d_diagnostics") or {}
            u = ueb_from_moments(d.get("mean"), d.get("std"), d.get("n"), d.get("B_clip"))
            if u is not None:
                vals.append(u)
        if vals:
            import numpy as np

            return float(np.median(vals))
    d = pl.get("d_diagnostics") or {}
    boot = pl.get("certification") or {}
    B = d.get("B_clip", boot.get("loss_bound", 13.815510557964274))
    mean = d.get("mean", boot.get("mean_D"))
    std = d.get("std")
    n = d.get("n", pl.get("n_cert"))
    return ueb_from_moments(mean, std, n, B)


def main():
    cohorts = {
        "Synthetic": load_pl(ROOT / "outputs/summary.json"),
        "METABRIC": load_pl(ROOT / "outputs/metabric/summary.json"),
        "TCGA-BRCA": load_pl(ROOT / "outputs/tcga_brca/summary.json"),
        "I-SPY1": load_pl(ROOT / "outputs/ispy1/summary.json"),
    }
    clinical = {k: cohorts[k] for k in ("METABRIC", "TCGA-BRCA", "I-SPY1")}
    paths = {
        "METABRIC": ROOT / "outputs/metabric/summary.json",
        "TCGA-BRCA": ROOT / "outputs/tcga_brca/summary.json",
        "I-SPY1": ROOT / "outputs/ispy1/summary.json",
    }

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Clinical certificates on virgin Cert. "
        r"\textbf{CRR-Boot}: empirical held-out selection gate "
        r"$U_{\mathrm{Boot}}{<}{-}\gamma$ with budget "
        r"$B_{\mathrm{Boot}}{=}\max(0,-U_{\mathrm{Boot}}-\gamma)$. "
        r"Primary operational $\gamma{=}0.01$; $B_{\mathrm{Boot}}$ uses that margin "
        r"($B_{\mathrm{Boot}}{=}\max(0,-U_{\mathrm{Boot}}-0.01)$). "
        r"Columns ``$\gamma{=}0$'' / ``$\gamma{=}0.01$'' report the held-out "
        r"selection action under each margin (candidate iff "
        r"$U_{\mathrm{Boot}}{<}{-}\gamma$). "
        r"\textbf{CRR-Formal} / \textbf{Formal-EB}: report-only "
        r"Hoeffding and Maurer--Pontil~(Prop.~\ref{prop:eb}) UCBs "
        r"(never the selection gate; reserve ``certified'' for Formal budgets). "
        r"Holdout $\bar D$: patient-mean of Cert $d_i$. "
        r"I-SPY1 aggregation (unified across "
        r"Tables~\ref{tab:clinical_cert}--\ref{tab:d_diagnostics} "
        r"and~\ref{tab:clipping_sens}): "
        r"$\bar D$ $=$ \emph{mean} of fold-level Cert $\bar D$; "
        r"$U_{\mathrm{Boot}}$, $U_{\mathrm{Formal}}$ $=$ \emph{median} of "
        r"fold-level UCBs; $U_{\mathrm{EB}}$ $=$ median fold-level Formal-EB UCB "
        r"(not patient-pooled; $N_{\mathrm{cert}}$ is per-fold; "
        r"ref$=$GBM fixed by config on every fold).}",
        r"\label{tab:clinical_cert}",
        r"\scriptsize",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Cohort & $N_{\mathrm{cert}}$ & $\bar D$ & $U_{\mathrm{Boot}}$ & "
        r"$B_{\mathrm{Boot}}$ & $U_{\mathrm{Formal}}$ & $U_{\mathrm{EB}}$ & "
        r"$B_{\mathrm{Formal}}$ & Action $\gamma{=}0$ & Primary $\gamma{=}0.01$ \\",
        r"\midrule",
    ]
    for name, pl in clinical.items():
        if pl is None:
            lines.append(
                f"{name} & --- & --- & --- & --- & --- & --- & --- & --- & --- \\\\"
            )
            continue
        boot = pl.get("certification") or {}
        formal = pl.get("certification_formal") or {}
        n = pl.get("n_cert", "---")
        mean_d, _ = mean_d_for_display(pl)
        U_b = pl.get("U_boot", boot.get("median_U", boot.get("U")))
        U_f = pl.get("U_formal", formal.get("median_U", formal.get("U")))
        U_eb = U_eb_for_cohort(name, pl, paths.get(name))
        B_f = pl.get("B_formal_certified", pl.get("B_cert_formal", 0.0))
        try:
            if U_f is not None and float(U_f) >= 0:
                B_f = 0.0
            else:
                B_f = max(0.0, -float(U_f))
        except Exception:
            B_f = 0.0
        try:
            u = float(U_b)
            act0 = "candidate" if u < 0.0 else "ref"
            act01 = "candidate" if u < -0.01 else "ref"
            # Primary operational budget at γ=0.01
            B_b = max(0.0, -u - 0.01)
        except Exception:
            act0 = pl.get("crr_deployed", "ref")
            act01 = "ref"
            B_b = 0.0
        label = name if name != "I-SPY1" else r"I-SPY1 (agg.\ stability)"
        n_s = str(n) if name != "I-SPY1" else f"{n}" + r"$^{\dagger}$"
        lines.append(
            f"{label} & {n_s} & {fmt(mean_d)} & {fmt(U_b)} & {fmt(B_b)} & "
            f"{fmt(U_f)} & {fmt(U_eb)} & {fmt(B_f)} & {act0} & {act01} \\\\"
        )

        if name == "I-SPY1":
            g = pl.get("certification_global") or {}
            pf = pl.get("certification_per_fold") or []
            n_ok = g.get(
                "n_folds_boot_certified",
                sum(1 for x in pf if x.get("boot_certified")),
            )
            n_fold = g.get("n_folds", len(pf) or 10)
            lines.append(
                r"\multicolumn{10}{l}{\scriptsize Fold-wise: "
                + f"{n_ok}/{n_fold}"
                + r" folds pass $U_{\mathrm{Boot}}{<}{-}\gamma$ "
                r"($\gamma{=}0$ sensitivity); "
                r"aggregate stability summary $=$ "
                + str(act01)
                + r" under primary $\gamma{=}0.01$ (not a deploy policy). "
                r"$^{\dagger}$per-fold Cert $n$. "
                r"$B_{\mathrm{Boot}}$ empirical; $B_{\mathrm{Formal}}$ "
                r"FS-certified; $U_{\mathrm{EB}}$ report-only.} \\"
            )

    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (OUT / "clinical_cert.tex").write_text("\n".join(lines))

    dlines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{$d_i$ diagnostics on Cert (clipped NLL $\varepsilon{=}10^{-6}$, "
        r"$B{=}{-}\log\varepsilon{\approx}13.8$). "
        r"Holdout: patient-level Cert sample. "
        r"I-SPY1: across-fold aggregates---$\bar D$ $=$ mean of fold-level "
        r"Cert $\bar D$; $U_{\mathrm{Boot}}$/$U_{\mathrm{Formal}}$ $=$ median of "
        r"fold-level UCBs (same rule as Table~\ref{tab:clinical_cert} / "
        r"Table~\ref{tab:clipping_sens} at $\varepsilon{=}10^{-6}$; "
        r"mean fold $U$ is \emph{not} reported here); "
        r"$n$ $=$ per-fold Cert size; $\max|d_i|$ $=$ max over folds.}",
        r"\label{tab:d_diagnostics}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Cohort & $n$ & $\bar D$ & $\max|d_i|$ & Formal radius & "
        r"$U_{\mathrm{Boot}}$ & $U_{\mathrm{Formal}}$ \\",
        r"\midrule",
    ]
    for name, d, pl in [
        (n, (cohorts[n] or {}).get("d_diagnostics") or {}, cohorts[n])
        for n in ("Synthetic", "METABRIC", "TCGA-BRCA", "I-SPY1")
        if cohorts[n] is not None
    ]:
        boot = pl.get("certification") or {}
        formal = pl.get("certification_formal") or {}
        mean_d, _ = mean_d_for_display(pl)
        Ub = pl.get("U_boot", boot.get("median_U", boot.get("U")))
        Uf = pl.get("U_formal", formal.get("median_U", formal.get("U")))
        n = d.get("n", pl.get("n_cert", "---"))
        n_s = str(n) if name != "I-SPY1" else f"{n}" + r"$^{\dagger}$"
        label = name if name != "I-SPY1" else r"I-SPY1 (across folds)"
        dlines.append(
            f"{label} & {n_s} & {fmt(mean_d)} & {fmt(d.get('max_abs'))} & "
            f"{fmt(d.get('hoeffding_radius'))} & {fmt(Ub)} & {fmt(Uf)} \\\\"
        )
    dlines.append(
        r"\multicolumn{7}{l}{\scriptsize $^{\dagger}$I-SPY1 $n$: per-fold Cert size "
        r"(median across folds), not pooled.} \\"
    )
    dlines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (OUT / "d_diagnostics.tex").write_text("\n".join(dlines))

    # ε-clipping sensitivity of U_Boot (and U_Formal)
    clines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{$\varepsilon$-clipping sensitivity of the \emph{gates} "
        r"($\varepsilon$ pre-fixed at $10^{-6}$ in configs; never chosen from Cert). "
        r"For each $\varepsilon$, recompute $d_i$ and report "
        r"$U_{\mathrm{Boot}}$ (4 decimals) with PASS/FAIL under "
        r"$U_{\mathrm{Boot}}{<}{-}\gamma$ (default $\gamma{=}0$), plus "
        r"$B_{\mathrm{Boot}}$ and Formal counterparts. "
        r"I-SPY1: $U_{\mathrm{Boot}}$/$U_{\mathrm{Formal}}$ $=$ "
        r"\emph{median} of fold-level UCBs at each $\varepsilon$ "
        r"(unified with Tables~\ref{tab:clinical_cert}--\ref{tab:d_diagnostics}; "
        r"at $\varepsilon{=}10^{-6}$ this yields $U_{\mathrm{Boot}}{=}0$, "
        r"$U_{\mathrm{Formal}}{=}6.280$---not the mean-fold values "
        r"$-0.021$/$6.003$). Boot column: fraction of folds with "
        r"$U_{\mathrm{Boot}}{<}{-}\gamma$.}",
        r"\label{tab:clipping_sens}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Cohort & $\varepsilon$ & $\bar D$ & $U_{\mathrm{Boot}}$ & Boot & "
        r"$B_{\mathrm{Boot}}$ & $U_{\mathrm{Formal}}$ & $B_{\mathrm{Formal}}$ \\",
        r"\midrule",
    ]
    for name in ("Synthetic", "METABRIC", "TCGA-BRCA", "I-SPY1"):
        pl = cohorts[name]
        if pl is None:
            continue
        rows = pl.get("clipping_sensitivity") or []
        if not rows:
            clines.append(f"{name} & --- & --- & --- & --- & --- & --- & --- \\\\")
            continue
        for i, row in enumerate(rows):
            lab = name if i == 0 else ""
            eps = row.get("eps")
            try:
                e = float(eps)
                exp = int(round(__import__("math").log10(e)))
                if abs(e - 10**exp) < 1e-12 * max(1, abs(e)):
                    eps_s = f"$10^{{{exp}}}$"
                else:
                    eps_s = f"{e:g}"
            except Exception:
                eps_s = str(eps)
            Ub = row.get("U_boot", row.get("U_Boot"))
            Bb = row.get("B_boot", row.get("B_Boot"))
            Uf = row.get("U_formal", row.get("U_Formal"))
            Bf = row.get("B_formal", row.get("B_Formal"))
            if Bf is None and Uf is not None:
                try:
                    Bf = max(0.0, -float(Uf))
                except Exception:
                    Bf = None
            if Bb is None and Ub is not None:
                try:
                    Bb = max(0.0, -float(Ub))
                except Exception:
                    Bb = None
            try:
                if name == "I-SPY1" and row.get("boot_certified_frac") is not None:
                    frac = float(row["boot_certified_frac"])
                    pass_s = f"{frac:.2f}"  # fraction of folds with U_Boot<0
                else:
                    pass_s = "PASS" if float(Ub) < 0 else "FAIL"
            except Exception:
                pass_s = "---"
            clines.append(
                f"{lab} & {eps_s} & {fmt(row.get('mean_D'))} & {fmt(Ub, 4)} & "
                f"{pass_s} & {fmt(Bb, 4)} & {fmt(Uf)} & {fmt(Bf)} \\\\"
            )
        clines.append(r"\midrule")
    if clines[-1] == r"\midrule":
        clines.pop()
    clines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (OUT / "clipping_sens.tex").write_text("\n".join(clines))
    print("Wrote", OUT / "clinical_cert.tex", OUT / "d_diagnostics.tex", OUT / "clipping_sens.tex")


if __name__ == "__main__":
    main()
