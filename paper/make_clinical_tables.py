#!/usr/bin/env python3
"""Build clinical result LaTeX tables from cohort summary.json files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)

COHORTS = {
    "metabric": ROOT / "outputs" / "metabric" / "summary.json",
    "tcga": ROOT / "outputs" / "tcga_brca" / "summary.json",
    "ispy1": ROOT / "outputs" / "ispy1" / "summary.json",
}

PRIMARY_GAMMA = 0.01

# Primary CRR = γ=0.01; γ=0 is sensitivity only.
METHODS = [
    ("lr", "LR"),
    ("gbm", "GBM"),
    ("mlp", "MLP"),
    ("val_best", "Cal argmin"),
    ("stacking", "Stacking"),
    ("weighted_ensemble", "Mixture-NLL ens."),
    ("moe_gate", "MoE gate"),
    ("srr", "SRR uncapped"),
    ("crr_primary", r"CRR-Boot (primary $\gamma{=}0.01$)"),
    ("crr_sens0", r"CRR-Boot ($\gamma{=}0$ sensitivity)"),
    ("O_RIC_star", r"$\widehat{\mathrm{RIC}}^\star$"),
    ("O_RIC", "RIC"),
    ("O3_hindsight", "O3 hindsight"),
]

DELTA_METHODS = METHODS


def _load(path: Path) -> dict:
    s = json.loads(path.read_text())
    return s["patient_level"], s


def _fmt(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and x != x):
            return "---"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "---"


def _fmt_ci(boot: dict | None, nd=3) -> str:
    if not boot:
        return "---"
    d = boot.get("delta")
    ci = boot.get("ci95")
    if d is None or d != d:
        return "---"
    if not ci:
        return _fmt(d, nd)
    return f"{d:.{nd}f} [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _zero_delta() -> dict:
    return {"delta": 0.0, "ci95": [0.0, 0.0], "metric": "nll"}


def _U_boot(pl: dict) -> float | None:
    try:
        return float(pl.get("U_boot", (pl.get("certification") or {}).get("U")))
    except Exception:
        return None


def _pass(pl: dict, gamma: float) -> bool:
    u = _U_boot(pl)
    return u is not None and u == u and u < -gamma


def _metric(pl: dict, key: str, name: str):
    m = pl.get("metrics", {}).get(key)
    if not m:
        return None
    return m.get(name)


def _crr_metric_blob(pl: dict, gamma: float, ispy: bool = False) -> dict | None:
    """Return metrics dict for CRR under margin γ (refuse ⇒ ref)."""
    mets = pl.get("metrics") or {}
    if ispy:
        if gamma >= PRIMARY_GAMMA - 1e-12:
            # Primary: aggregate stability (majority); currently refuse ⇒ ref.
            return mets.get("crr_global") or mets.get("ref")
        # γ=0 sensitivity: fold-wise Boot gates
        return mets.get("crr_foldwise") or mets.get("crr") or mets.get("srr")
    if _pass(pl, gamma):
        return mets.get("srr") or mets.get("crr")
    return mets.get("ref")


def _resolve_metric_key(pl: dict, key: str) -> str:
    mets = pl.get("metrics") or {}
    if key in mets:
        return key
    if key in ("crr_foldwise", "crr_global", "crr_primary", "crr_sens0") and "crr" in mets:
        return "crr"
    return key


def _metric_for(pl: dict, key: str, name: str, *, ispy: bool = False):
    if key == "crr_primary":
        blob = _crr_metric_blob(pl, PRIMARY_GAMMA, ispy=ispy)
        return None if blob is None else blob.get(name)
    if key == "crr_sens0":
        blob = _crr_metric_blob(pl, 0.0, ispy=ispy)
        return None if blob is None else blob.get(name)
    rk = _resolve_metric_key(pl, key)
    return _metric(pl, rk, name)


def _resolve_boot(pl: dict, key: str, *, ispy: bool = False) -> dict | None:
    boot = pl.get("bootstrap_vs_ref") or {}
    if key == "crr_primary":
        if ispy:
            # Aggregate refuse under primary ⇒ Δ=0
            if not pl.get("crr_certified"):
                return _zero_delta()
            return boot.get("crr_global") or pl.get("bootstrap_crr_global_minus_ref_nll") or _zero_delta()
        if _pass(pl, PRIMARY_GAMMA):
            return boot.get("srr") or pl.get("bootstrap_srr_minus_ref_nll")
        return _zero_delta()
    if key == "crr_sens0":
        if ispy:
            return (
                boot.get("crr_foldwise")
                or boot.get("crr")
                or pl.get("bootstrap_crr_foldwise_minus_ref_nll")
            )
        if _pass(pl, 0.0):
            return (
                boot.get("srr")
                or boot.get("crr")
                or pl.get("bootstrap_srr_minus_ref_nll")
                or pl.get("bootstrap_crr_minus_ref_nll")
            )
        return _zero_delta()
    if key in boot:
        return boot[key]
    if key == "srr":
        return boot.get("srr") or pl.get("bootstrap_srr_minus_ref_nll")
    return boot.get(key)


def _fmt_ispy_fold_delta(pl: dict, key: str, nd: int = 3) -> str:
    folds = pl.get("_folds") or []
    if key == "crr_primary":
        # Primary aggregate refuse ⇒ all-zero fold Δ
        if not pl.get("crr_certified"):
            return f"{0.0:.{nd}f} [{0.0:.{nd}f},{0.0:.{nd}f}]"
        key = "srr"
    if key == "crr_sens0":
        key = "crr_foldwise"
    deltas = []
    for fr in folds:
        b = (fr.get("bootstrap_vs_ref") or {}).get(key)
        if key in ("crr_foldwise",) and b is None:
            b = (fr.get("bootstrap_vs_ref") or {}).get("crr")
        if b and b.get("delta") == b.get("delta"):
            deltas.append(float(b["delta"]))
    if not deltas:
        boot = _resolve_boot(pl, key if key != "crr_foldwise" else "crr_sens0", ispy=True)
        if boot and boot.get("delta") == boot.get("delta"):
            return f"{boot['delta']:.{nd}f} [fold-dist n/a]"
        return "---"
    arr = np.asarray(deltas, dtype=float)
    med = float(np.median(arr))
    q25, q75 = float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))
    return f"{med:.{nd}f} [{q25:.{nd}f}, {q75:.{nd}f}]"


def _write_soft_cert(cohorts: dict) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Pre-fixed soft-combination virgin-Cert audits "
        r"(separate from the hard-routing CRR gate; \emph{not} multi-arm "
        r"selection on Cert). "
        r"\textbf{Primary soft candidate:} Cal simplex mixture-NLL convex ensemble "
        r"(feasible $Z$-constant mixture). "
        r"Logistic stacking and MoE are \emph{sensitivity} comparators only "
        r"(broader / matched-$Z$ classes) and do \emph{not} define the clinical "
        r"COMBINE/KEEP action. "
        r"For each candidate, $d_i{=}\ell_{\mathrm{soft},i}-\ell_{\mathrm{ref},i}$ "
        r"on Cert yields $U_{\mathrm{Boot}}^{\mathrm{soft}}$. "
        r"Primary soft action uses $\gamma{=}0.01$ on the weighted ensemble "
        r"(COMBINE/KEEP); sensitivity rows report Boot pass/fail only. "
        r"$\gamma{=}0$ is zero-margin sensitivity. "
        r"I-SPY1: median fold $U$ (aggregate stability).}",
        r"\label{tab:soft_cert}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Cohort & Role & Soft candidate & $U_{\mathrm{Boot}}$ & "
        r"Gate $\gamma{=}0$ & Gate $\gamma{=}0.01$ & "
        r"Hard CRR primary \\",
        r"\midrule",
    ]
    hard_primary = {
        "metabric": "KEEP",
        "tcga": "KEEP",
        "ispy1": "KEEP",
    }
    labels = {
        "metabric": "METABRIC",
        "tcga": "TCGA-BRCA",
        "ispy1": "I-SPY1 (agg.)",
    }
    # Primary first: NLL-weighted convex mixture; stacking/MoE = sensitivity only.
    soft_rows = [
        ("weighted_ensemble", "primary", r"Mixture-NLL ens."),
        ("stacking", "sensitivity", "Stacking"),
        ("moe_gate", "sensitivity", "MoE gate"),
    ]
    for cname in ("metabric", "tcga", "ispy1"):
        pl = cohorts[cname]
        soft = pl.get("certification_soft") or {}
        first = True
        for skey, role, slab in soft_rows:
            row = soft.get(skey)
            if not row:
                continue
            u = row.get("U", row.get("median_U"))
            a0_raw = row.get("action_gamma0") or ("combine" if float(u) < 0 else "keep")
            a1_raw = row.get("action_primary") or (
                "combine" if float(u) < -PRIMARY_GAMMA else "keep"
            )
            if role == "primary":
                a0, a1 = a0_raw, a1_raw
            else:
                # Sensitivity: report Boot pass/fail only; do not mint COMBINE/KEEP.
                a0 = "pass" if a0_raw == "combine" else "fail"
                a1 = "pass" if a1_raw == "combine" else "fail"
            cohort_cell = labels[cname] if first else ""
            hard = hard_primary[cname] if first else ""
            first = False
            lines.append(
                f"{cohort_cell} & {role} & {slab} & {_fmt(u, 3)} & "
                f"{a0} & {a1} & {hard} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    (OUT / "soft_cert.tex").write_text("\n".join(lines))


def main():
    cohorts = {}
    meta = {}
    for name, path in COHORTS.items():
        if not path.exists():
            raise FileNotFoundError(path)
        pl, summary = _load(path)
        mets = pl.setdefault("metrics", {})
        if "crr" in mets:
            mets.setdefault("crr_foldwise", mets["crr"])
            mets.setdefault("crr_global", mets.get("ref") if not pl.get("crr_certified") else mets["crr"])
        if summary.get("folds"):
            pl["_folds"] = summary["folds"]
        cohorts[name] = pl
        meta[name] = summary

    # --- Main scores table (NLL / Brier / AUROC) ---
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Full clinical results (patient-level). METABRIC: 60m RFS, $N{=}2185$, "
        r"ref$=$GBM (\texttt{ref\_name} fixed). TCGA-BRCA: 60m DFS, $N{=}264$, "
        r"ref$=$LR (\texttt{ref\_name} fixed incumbent). "
        r"\emph{Cal argmin} row: Test NLL of the Cal-NLL argmin among \{LR,GBM,MLP\} "
        r"(diagnostic; may differ from deployed ref when config fixes the incumbent). "
        r"I-SPY1: 3y RFS radiomics stress set, $N{=}145$, 5$\times$2-fold mean, "
        r"\textbf{ref$=$GBM fixed by config} on every fold (GBM re-fit per fold; not Cal argmin). "
        r"\textbf{CRR-Boot (primary $\gamma{=}0.01$)}: held-out selection under the operational "
        r"margin (refuse $\Rightarrow$ metrics equal ref). "
        r"\textbf{CRR-Boot ($\gamma{=}0$ sensitivity)}: zero-margin gate for comparison "
        r"(I-SPY1: fold-wise Boot; holdout: uncapped \SRR\ when $U_{\mathrm{Boot}}{<}0$). "
        r"Lower NLL/Brier better; higher AUROC better. "
        r"$\widehat{\mathrm{RIC}}^\star$ is a clinical proxy (dominance not guaranteed).}",
        r"\label{tab:clinical_main}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccc ccc c}",
        r"\toprule",
        r" & \multicolumn{3}{c}{METABRIC} & \multicolumn{3}{c}{TCGA-BRCA} & I-SPY1 \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}",
        r"Method & NLL & Brier & AUROC & NLL & Brier & AUROC & NLL \\",
        r"\midrule",
    ]
    for key, lab in METHODS:
        row = [lab]
        for cname in ("metabric", "tcga"):
            pl = cohorts[cname]
            row += [
                _fmt(_metric_for(pl, key, "nll")),
                _fmt(_metric_for(pl, key, "brier")),
                _fmt(_metric_for(pl, key, "auroc")),
            ]
        pl = cohorts["ispy1"]
        row.append(_fmt(_metric_for(pl, key, "nll", ispy=True)))
        lines.append(" & ".join(row) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ]
    (OUT / "clinical_main.tex").write_text("\n".join(lines))

    # --- Extended metrics: AUPRC + ECE ---
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Extended clinical metrics (AUPRC$\uparrow$, ECE$\downarrow$). "
        r"I-SPY1 reports fold-mean; CRR rows follow Table~\ref{tab:clinical_main}.}",
        r"\label{tab:clinical_ext}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcc cc cc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{METABRIC} & \multicolumn{2}{c}{TCGA} & \multicolumn{2}{c}{I-SPY1} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Method & AUPRC & ECE & AUPRC & ECE & AUPRC & ECE \\",
        r"\midrule",
    ]
    for key, lab in METHODS:
        row = [lab]
        for cname in ("metabric", "tcga", "ispy1"):
            pl = cohorts[cname]
            row += [
                _fmt(_metric_for(pl, key, "auprc", ispy=(cname == "ispy1"))),
                _fmt(_metric_for(pl, key, "ece", ispy=(cname == "ispy1"))),
            ]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    (OUT / "clinical_ext.tex").write_text("\n".join(lines))

    # --- ΔNLL vs ref with CI ---
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Paired $\Delta\mathrm{NLL}=\mathrm{NLL}_{\mathrm{method}}-\mathrm{NLL}_{\mathrm{ref}}$ "
        r"(negative $=$ better than ref). "
        r"METABRIC/TCGA: patient-block bootstrap point estimate with 95\% CI on holdout Test. "
        r"I-SPY1: \emph{fold-wise} median $\Delta$ with $[q_{25},q_{75}]$ across the 10 folds "
        r"(repeated-CV distribution; \textbf{not} a population 95\% CI---averaging fold CI "
        r"endpoints would be invalid for a certification paper). "
        r"Primary CRR ($\gamma{=}0.01$) refuses on all three cohorts $\Rightarrow$ $\Delta{=}0$. "
        r"Oracles are diagnostic (O3 peeks at $y$). "
        r"Ladder footer: a negative $\widehat{\Delta}_{\mathrm{pop}}{=}L_{\mathrm{ref}}{-}L_{\widehat{\mathrm{RIC}}^\star}$ "
        r"is \textbf{unidentified} population recoverability (proxy failure), "
        r"\emph{not} negative $\Delta_{\mathrm{pop}}$.}",
        r"\label{tab:clinical_delta}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Method & METABRIC $\Delta$NLL [95\% CI] & TCGA $\Delta$NLL [95\% CI] & "
        r"I-SPY1 $\Delta$ med $[q_{25},q_{75}]$ \\",
        r"\midrule",
    ]
    for key, lab in DELTA_METHODS:
        row = [lab]
        for cname in ("metabric", "tcga"):
            pl = cohorts[cname]
            boot = _resolve_boot(pl, key)
            if boot is None:
                m_nll = _metric_for(pl, key, "nll")
                ref_nll = _metric(pl, "ref", "nll")
                if ref_nll is not None and m_nll is not None and ref_nll == ref_nll and m_nll == m_nll:
                    row.append(_fmt(m_nll - ref_nll) + " [---]")
                else:
                    row.append("---")
            else:
                row.append(_fmt_ci(boot))
        row.append(_fmt_ispy_fold_delta(cohorts["ispy1"], key))
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    mb_opp = cohorts["metabric"].get("opportunity") or {}
    tc_opp = cohorts["tcga"].get("opportunity") or {}
    is_opp = cohorts["ispy1"].get("opportunity") or {}

    def _ladder_proxy(opp: dict) -> str:
        dpop = opp.get("delta_pop_hat")
        dhind = opp.get("delta_hindsight")
        if dpop is not None and float(dpop) < 0:
            return (
                r"\textbf{unidentified} (proxy ${=}{"
                + _fmt(dpop)
                + r"}$)~/~"
                + _fmt(dhind)
            )
        return _fmt(dpop) + "/" + _fmt(dhind)

    ladder_note = (
        r"\multicolumn{4}{p{0.95\textwidth}}{\textit{Ladder:} true "
        r"$\Delta_{\mathrm{pop}}\ge 0$ is unidentified on these cohorts "
        r"(proxy $\widehat{\mathrm{RIC}}^\star$ fails dominance). Report proxy "
        r"$\widehat{\Delta}_{\mathrm{pop}}{=}L_{\mathrm{ref}}{-}L_{\widehat{\mathrm{RIC}}^\star}$ "
        r"(not a population claim) / $\Delta_{\mathrm{hind}}$: MET "
        + _ladder_proxy(mb_opp)
        + r"; TCGA "
        + _ladder_proxy(tc_opp)
        + r"; I-SPY1 "
        + _ladder_proxy(is_opp)
        + r".} \\"
    )
    lines.append(ladder_note)
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
        "",
    ]
    (OUT / "clinical_delta.tex").write_text("\n".join(lines))

    _write_soft_cert(cohorts)

    # Markdown mirror for quick inspection
    md = ["# Clinical results", ""]
    md.append("## Main (NLL / Brier / AUROC)")
    md.append(
        "| Method | MB NLL | MB Brier | MB AUROC | TCGA NLL | TCGA Brier | TCGA AUROC | I-SPY1 NLL |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, lab in METHODS:
        cells = [lab.replace("$", "").replace(r"\widehat{\mathrm{RIC}}^\star", "RIC*")]
        for cname in ("metabric", "tcga"):
            pl = cohorts[cname]
            cells += [
                _fmt(_metric_for(pl, key, "nll")),
                _fmt(_metric_for(pl, key, "brier")),
                _fmt(_metric_for(pl, key, "auroc")),
            ]
        pl = cohorts["ispy1"]
        cells.append(_fmt(_metric_for(pl, key, "nll", ispy=True)))
        md.append("| " + " | ".join(cells) + " |")
    md.append("")
    md.append("## ΔNLL method−ref [95% CI]")
    md.append("| Method | METABRIC | TCGA | I-SPY1 |")
    md.append("|---|---|---|---|")
    for key, lab in DELTA_METHODS:
        cells = [lab.replace("$", "").replace(r"\widehat{\mathrm{RIC}}^\star", "RIC*")]
        for cname in ("metabric", "tcga"):
            cells.append(_fmt_ci(_resolve_boot(cohorts[cname], key)))
        cells.append(_fmt_ispy_fold_delta(cohorts["ispy1"], key))
        md.append("| " + " | ".join(cells) + " |")
    (OUT / "clinical_results.md").write_text("\n".join(md))
    print(f"Wrote tables to {OUT}")


if __name__ == "__main__":
    main()
