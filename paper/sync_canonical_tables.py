#!/usr/bin/env python3
"""Regenerate derivative paper tables from canonical summaries only."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.bootstrap_ucb import BOOT_VARIANTS, bootstrap_ucb_all_variants  # noqa: E402
from srr.canonical_io import cert_scalars, load_cert_d, load_patient_level  # noqa: E402
from srr.certify import (  # noqa: E402
    betting_ucb,
    clt_ucb,
    difference_diagnostics,
    formal_noninferiority,
)
from srr.decision_curve import max_net_benefit_gain  # noqa: E402

import math

PAPER = ROOT / "paper" / "tables"
GAMMA_HARMS = (0.01, 0.02, 0.05, 0.10)
GAMMA_PRIMARY = 0.01


def _tex_boot_variants_clinical() -> str:
    rows = []
    variant_rows = []
    for label in ("METABRIC", "TCGA-BRCA"):
        pl = load_patient_level(label)
        scal = cert_scalars(pl)
        d = load_cert_d(label)
        if d is None:
            d = np.array([scal["mean_D"]])  # fallback: no skew; variants from U_boot only
            diag = {
                "skew": float("nan"),
                "kurtosis_excess": float("nan"),
                "max_abs": scal["max_abs_d"],
                "mean": scal["mean_D"],
            }
        else:
            diag = difference_diagnostics(d)
        rows.append(
            {
                "cohort": label,
                "n": scal["n_cert"],
                "skew": diag.get("skew", float("nan")),
                "kurt": diag.get("kurtosis_excess", float("nan")),
                "max_abs": scal["max_abs_d"],
                "mean_D": scal["mean_D"],
            }
        )
        if d is not None and len(d) > 1:
            variants = bootstrap_ucb_all_variants(
                d, alpha=0.05, n_boot=400, seed=7, margin_gamma=0.01
            )
        else:
            # Scalar fallback: all variants share canonical U_boot pass rule
            passes = bool(scal["U_boot"] < -0.01)
            variants = {v: {"passes": passes} for v in BOOT_VARIANTS}
        for variant in BOOT_VARIANTS:
            variant_rows.append((label, variant, variants[variant]["passes"]))

    labels = {
        "percentile": "Percentile",
        "studentized": "Studentized",
        "bca": "BCa",
        "t_one_sided": "One-sided $t$",
        "median_boot": "Median boot.",
        "wilcoxon": "Wilcoxon",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Real Cert $d_i{=}L_{\mathrm{SRR}}{-}L_{\mathrm{ref}}$ diagnostics "
        r"(uncapped \SRR\ vs.\ ref on virgin Cert; synchronized with "
        r"Tables~\ref{tab:clinical_cert}--\ref{tab:d_diagnostics}) and bootstrap "
        r"variant pass at primary $\gamma{=}0.01$ (Y/N).}",
        r"\label{tab:boot_variants_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrcccccc}",
        r"\toprule",
        r"Cohort & $n$ & skew & kurt & $\max|d|$ & $\bar D$ & "
        + " & ".join(labels[v] for v in BOOT_VARIANTS)
        + r" \\",
        r"\midrule",
    ]
    for r in rows:
        passes = {
            v: next(p for c, vv, p in variant_rows if c == r["cohort"] and vv == v)
            for v in BOOT_VARIANTS
        }
        cells = " & ".join("Y" if passes[v] else "N" for v in BOOT_VARIANTS)
        sk = f"{r['skew']:.2f}" if np.isfinite(r["skew"]) else "---"
        ku = f"{r['kurt']:.1f}" if np.isfinite(r["kurt"]) else "---"
        lines.append(
            f"{r['cohort']} & {r['n']} & {sk} & {ku} & {r['max_abs']:.2f} & "
            f"{r['mean_D']:.3f} & {cells} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_formal_ni_clinical() -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Formal non-inferiority (harm control) on virgin Cert $d_i$ "
        r"(synchronized with Table~\ref{tab:clinical_cert}). "
        r"Pass iff $U_{\mathrm{Formal}}{<}\gamma_{\mathrm{harm}}$. "
        r"At clinical $n$ the clipped-NLL Hoeffding radius dominates.}",
        r"\label{tab:formal_ni_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Cohort & $n$ & $\bar D$ & $U_{\mathrm{Formal}}$ & "
        r"$\gamma_{\mathrm{harm}}{=}0.01$ & $0.02$ & $0.05$ & $0.10$ \\",
        r"\midrule",
    ]
    for label in ("METABRIC", "TCGA-BRCA"):
        scal = cert_scalars(load_patient_level(label))
        d = load_cert_d(label)
        cells = []
        for gh in GAMMA_HARMS:
            if d is not None and len(d) > 1:
                ni = formal_noninferiority(d, gamma_harm=gh)
                cells.append("Y" if ni["passes"] else "N")
            else:
                cells.append("Y" if scal["U_formal"] < gh else "N")
        lines.append(
            f"{label} & {scal['n_cert']} & {scal['mean_D']:.3f} & {scal['U_formal']:.3f} & "
            + " & ".join(cells)
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_gamma_margin_sweep() -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{CRR-Boot margin sweep (canonical run; pass iff "
        r"$U_{\mathrm{Boot}}{<}{-}\gamma$). Synchronized with "
        r"Table~\ref{tab:clinical_cert}.}",
        r"\label{tab:gamma_margin_sweep}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cohort & $U_{\mathrm{Boot}}$ & $\bar D$ & $\gamma^\ast$ & Pass $\gamma{=}0$ & Pass $\gamma{=}0.01$ & Test $\Delta$NLL \\",
        r"\midrule",
    ]
    for label in ("METABRIC", "TCGA-BRCA"):
        pl = load_patient_level(label)
        scal = cert_scalars(pl)
        u, md = scal["U_boot"], scal["mean_D"]
        delta = pl["metrics"]["crr"]["nll"] - pl["metrics"]["ref"]["nll"]
        gs = max(0.0, -u) if u < 0 else 0.0
        gs_s = f"{gs:.4f}" if gs > 0 else "---"
        lines.append(
            f"{label} & {u:.4f} & {md:.3f} & {gs_s} & "
            f"{'yes' if u < 0 else 'no'} & {'yes' if u < -0.01 else 'no'} & {delta:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_tcga_pfs_sens() -> str:
    """DFS row from canonical summary; PFS from phase2 summary if present."""
    dfs = cert_scalars(load_patient_level("TCGA-BRCA"))
    pl_dfs = load_patient_level("TCGA-BRCA")
    delta_dfs = pl_dfs["metrics"]["crr"]["nll"] - pl_dfs["metrics"]["ref"]["nll"]
    pfs_path = ROOT / "outputs" / "phase2" / "summary.json"
    if pfs_path.exists():
        import json

        pfs = json.loads(pfs_path.read_text()).get("tcga_pfs", {})
    else:
        pfs = {}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{TCGA-BRCA endpoint sensitivity. DFS row synchronized with "
        r"Table~\ref{tab:clinical_cert}; PFS uses the same protocol at 60 months.}",
        r"\label{tab:tcga_pfs_sens}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Endpoint & $N$ & $e$ & Ref & $U_{\mathrm{Boot}}$ & Pass $\gamma{=}0.01$ & $\Delta$NLL Test \\",
        r"\midrule",
        f"DFS (primary) & 264 & 74 & {dfs['ref_name']} & {dfs['U_boot']:.4f} & "
        f"{'yes' if dfs['U_boot'] < -0.01 else 'no'} & {delta_dfs:.3f} \\\\",
    ]
    if pfs:
        lines.append(
            f"PFS (sensitivity) & {pfs.get('n_patients', 344)} & {pfs.get('n_events', 123)} & "
            f"{pfs.get('ref_name', 'lr')} & {pfs.get('U_boot', float('nan')):.4f} & "
            f"{'yes' if pfs.get('U_boot', 1) < -0.01 else 'no'} & "
            f"{pfs.get('delta_nll_test', 0):.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _trim_mean(d: np.ndarray, proportion: float = 0.1) -> float:
    x = np.sort(np.asarray(d, dtype=float))
    k = int(len(x) * proportion)
    if len(x) <= 2 * k:
        return float(np.mean(x))
    return float(np.mean(x[k : len(x) - k]))


def _tex_d_diagnostics() -> str:
    """Unified Cert $d_i$ audit (tail dominance + gate widths)."""
    import json

    rows = []
    synth_path = ROOT / "outputs" / "summary.json"
    if not synth_path.exists():
        synth_path = ROOT / "outputs" / "synthetic" / "summary.json"
    if synth_path.exists():
        pl = json.loads(synth_path.read_text()).get("patient_level") or {}
        dd = pl.get("d_diagnostics") or {}
        cert = pl.get("certification") or {}
        formal = pl.get("certification_formal") or {}
        rows.append(
            {
                "cohort": "Synthetic",
                "n": int(dd.get("n", pl.get("n_cert", 0))),
                "mean_D": float(dd.get("mean", cert.get("mean_D", 0))),
                "sum_D": float(dd.get("mean", 0)) * int(dd.get("n", 0)),
                "max_abs": float(dd.get("max_abs", 0)),
                "trim10": float("nan"),
                "skew": float("nan"),
                "U_boot": float(pl.get("U_boot", cert.get("U", float("nan")))),
                "U_formal": float(pl.get("U_formal", formal.get("U", float("nan")))),
            }
        )
    for label in ("METABRIC", "TCGA-BRCA"):
        d_nll = load_cert_d(label, kind="nll")
        if d_nll is None:
            continue
        pl = load_patient_level(label)
        sc = cert_scalars(pl)
        diag = difference_diagnostics(d_nll)
        rows.append(
            {
                "cohort": label,
                "n": int(len(d_nll)),
                "mean_D": float(np.mean(d_nll)),
                "sum_D": float(np.sum(d_nll)),
                "max_abs": float(np.max(np.abs(d_nll))),
                "trim10": _trim_mean(d_nll, 0.1),
                "skew": float(diag.get("skew", float("nan"))),
                "U_boot": float(sc["U_boot"]),
                "U_formal": float(sc["U_formal"]),
            }
        )
    pl_i = load_patient_level("I-SPY1")
    dd = pl_i.get("d_diagnostics") or {}
    sc_i = cert_scalars(pl_i)
    n_isp = int(dd.get("n", 29))
    mean_isp = float(dd.get("mean", float("nan")))
    rows.append(
        {
            "cohort": "I-SPY1 (across folds)",
            "n": n_isp,
            "mean_D": mean_isp,
            "sum_D": mean_isp * n_isp,
            "max_abs": float(dd.get("max_abs", float("nan"))),
            "trim10": float("nan"),
            "skew": float("nan"),
            "U_boot": float(sc_i["U_boot"]),
            "U_formal": float(sc_i["U_formal"]),
        }
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Cert $d_i$ audit (clipped NLL unless noted). "
        r"$\sum d_i=n\bar D$; when $\max|d_i|>|\sum d_i|$ the mean is tail-dominated. "
        r"$\bar D_{10\%}$: 10\% trimmed mean sensitivity. "
        r"I-SPY1: fold aggregates ($n$ per-fold; no pooled vector).}",
        r"\label{tab:d_diagnostics}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Cohort & $n$ & $\bar D$ & $\sum d_i$ & $\max|d_i|$ & $\bar D_{10\%}$ & skew & "
        r"$U_{\mathrm{Boot}}$ & $U_{\mathrm{Formal}}$ \\",
        r"\midrule",
    ]
    for r in rows:
        sk = f"{r['skew']:.1f}" if np.isfinite(r["skew"]) else "---"
        tr = f"{r['trim10']:.3f}" if np.isfinite(r["trim10"]) else "---"
        n_s = str(r["n"]) + (r"$^{\dagger}$" if "I-SPY1" in str(r["cohort"]) else "")
        lines.append(
            f"{r['cohort']} & {n_s} & {r['mean_D']:.3f} & {r['sum_D']:.1f} & "
            f"{r['max_abs']:.2f} & {tr} & {sk} & {r['U_boot']:.3f} & {r['U_formal']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\multicolumn{9}{l}{\scriptsize $^{\dagger}$I-SPY1 $n$: per-fold Cert size (median), not pooled.} \\",
        r"\end{tabular}}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _tex_cert_d_tail() -> str:
    """Backward-compatible alias; merged into d_diagnostics."""
    return _tex_d_diagnostics()


def _hoeffding_n_required(*, B: float, margin: float, alpha: float = 0.05) -> int:
    """Smallest $n$ with Hoeffding radius $<$ margin (boundary at $\mu=0$)."""
    if margin <= 0:
        return 10**9
    loga = math.log(1.0 / alpha)
    return int(math.ceil(2.0 * B**2 * loga / margin**2))


def _eb_linear_n_required(*, B: float, margin: float, alpha: float = 0.05) -> int:
    """$n$ where Maurer--Pontil linear term alone equals margin ($R=2B$)."""
    R = 2.0 * B
    log2a = math.log(2.0 / alpha)
    if margin <= 0:
        return 10**9
    return int(math.ceil(1.0 + 7.0 * R * log2a / (3.0 * margin)))


def _tex_formal_required_n() -> str:
    from srr.certify import difference_brier_bound, difference_loss_bound

    alpha, gamma, gamma_h = 0.05, 0.01, 0.01
    specs = (
        ("Clipped NLL", difference_loss_bound(1e-6)),
        ("Brier", difference_brier_bound()),
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Formal certificate sample-size requirements at $\alpha{=}0.05$ "
        r"(Hoeffding / Formal-EB linear term). NI pass needs radius${<}\gamma_{\mathrm{harm}}$ "
        r"at $\mu{=}0$; superiority at $\mu{=}{-}0.02$ needs radius${<}0.01$. "
        r"Clinical Cert $n{\in}\{39,327\}$ is orders of magnitude below NLL requirements.}",
        r"\label{tab:formal_required_n}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Loss bound $B$ & $n_{\mathrm{NI}}$ ($\gamma_{\mathrm{harm}}{=}0.01$) & "
        r"$n_{\mathrm{sup}}$ ($\mu{=}{-}0.02$, $\gamma{=}0.01$) & "
        r"$n_{\mathrm{EB,lin}}$ ($\gamma_{\mathrm{harm}}{=}0.01$) \\",
        r"\midrule",
    ]
    for name, B in specs:
        n_ni = _hoeffding_n_required(B=B, margin=gamma_h, alpha=alpha)
        n_sup = _hoeffding_n_required(B=B, margin=0.01, alpha=alpha)
        n_eb = _eb_linear_n_required(B=B, margin=gamma_h, alpha=alpha)
        lines.append(
            f"{name} (${B:.2f}$) & ${n_ni:,}$ & ${n_sup:,}$ & ${n_eb:,}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_soft_boot_ni() -> str:
    rows = []
    for label in ("METABRIC", "TCGA-BRCA"):
        pl = load_patient_level(label)
        soft = pl.get("certification_soft") or {}
        primary = soft.get("weighted_ensemble")
        if not primary:
            continue
        ni = bool(primary["U"] < GAMMA_PRIMARY)
        rows.append(
            {
                "cohort": label,
                "candidate": "Mixture-NLL",
                "U_boot_soft": float(primary["U"]),
                "mean_D_soft": float(primary.get("mean_D", float("nan"))),
                "boot_sup": bool(primary["U"] < -GAMMA_PRIMARY),
                "boot_ni": ni,
                "U_boot_hard": float(pl["U_boot"]),
            }
        )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Boot harm-control vs.\ superiority on canonical Cert (mixture-NLL soft "
        r"audit vs.\ hard \SRR\ $U_{\mathrm{Boot}}$). Soft NI: pass iff "
        r"$U_{\mathrm{Boot}}{<}\gamma_{\mathrm{harm}}$ with $\gamma_{\mathrm{harm}}{=}0.01$ "
        r"(refuse-aligned). Hard superiority: $U_{\mathrm{Boot}}{<}{-}\gamma$.}",
        r"\label{tab:soft_boot_ni}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Cohort & $U_{\mathrm{Boot}}^{\mathrm{soft}}$ & Sup.\ $\gamma{=}0.01$ & "
        r"NI $\gamma_{\mathrm{harm}}{=}0.01$ & $U_{\mathrm{Boot}}^{\mathrm{hard}}$ & Hard primary \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['cohort']} & {r['U_boot_soft']:.3f} & "
            f"{'Y' if r['boot_sup'] else 'N'} & {'Y' if r['boot_ni'] else 'N'} & "
            f"{r['U_boot_hard']:.3f} & {'ref' if r['U_boot_hard'] >= -GAMMA_PRIMARY else 'route'} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_gamma_dca_anchor() -> str:
    """Link operational γ to ref NLL scale and DCA net-benefit headroom on Test."""
    rows = []
    for label in ("METABRIC", "TCGA-BRCA"):
        pl = load_patient_level(label)
        scal = cert_scalars(pl)
        ref_nll = float(pl["metrics"]["ref"]["nll"])
        y = np.asarray(pl["test_y"], dtype=float)
        p_ref = np.asarray(pl["test_p_ref"], dtype=float)
        p_srr = np.asarray(pl["test_p_srr"], dtype=float)
        p_crr = np.asarray(pl["test_p_crr"], dtype=float)
        srr_nb = max_net_benefit_gain(y, p_srr, p_ref)
        crr_nb = max_net_benefit_gain(y, p_crr, p_ref)
        rows.append(
            {
                "cohort": label,
                "ref_nll": ref_nll,
                "gamma_frac": GAMMA_PRIMARY / ref_nll,
                "u_boot": scal["U_boot"],
                "max_dnb_srr": srr_nb["max_delta_nb"],
                "pt_srr": srr_nb["threshold_at_max"],
                "max_dnb_crr": crr_nb["max_delta_nb"],
                "dnb_10_srr": srr_nb["delta_nb_at_10pct"],
            }
        )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Operational margin $\gamma{=}0.01$ NLL anchored to the reference "
        r"Test scale and decision-curve headroom (canonical run). "
        r"$\gamma/L_{\mathrm{ref}}$ is the pre-fixed margin as a fraction of ref NLL; "
        r"$\max\Delta\mathrm{NB}$ is the largest Test net-benefit gain of uncapped \SRR\ "
        r"or CRR deploy over ref across $p_t\in[0.01,0.50]$. "
        r"$\gamma$ is \emph{not} chosen from these curves (fixed before Cert).}",
        r"\label{tab:gamma_dca_anchor}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Cohort & $L_{\mathrm{ref}}$ & $\gamma/L_{\mathrm{ref}}$ & $U_{\mathrm{Boot}}$ & "
        r"$\max\Delta\mathrm{NB}_{\mathrm{SRR}}$ & $p_t^\ast$ & $\max\Delta\mathrm{NB}_{\mathrm{CRR}}$ & "
        r"$\Delta\mathrm{NB}$ @ $p_t{=}0.10$ \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['cohort']} & {r['ref_nll']:.3f} & {r['gamma_frac']:.3f} & {r['u_boot']:.4f} & "
            f"{r['max_dnb_srr']:.4f} & {r['pt_srr']:.2f} & {r['max_dnb_crr']:.4f} & "
            f"{r['dnb_10_srr']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _tex_run_manifest(manifest: dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Canonical run manifest (single source for Cert $\bar D$, "
        r"$U_{\mathrm{Boot}}$, $U_{\mathrm{Formal}}$). All clinical Cert tables "
        r"in this revision trace to these summaries unless noted as simulation-only.}",
        r"\label{tab:run_manifest}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Cohort & Summary JSON & $n_{\mathrm{cert}}$ & $\bar D$ & $U_{\mathrm{Boot}}$ & $U_{\mathrm{Formal}}$ & Ref \\",
        r"\midrule",
    ]
    for cohort, info in manifest.get("cohorts", {}).items():
        summary_tex = info["summary"].replace("_", r"\_")
        lines.append(
            f"{cohort} & \\texttt{{{summary_tex}}} & {info['n_cert']} & "
            f"{info['mean_D']:.3f} & {info['U_boot']:.4f} & {info['U_formal']:.3f} & {info['ref_name']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _legacy_row(summary_path: Path) -> dict | None:
    import json

    if not summary_path.exists():
        return None
    s = json.loads(summary_path.read_text())
    pl = s.get("patient_level") or s
    cert = pl.get("certification") or {}
    m = pl.get("metrics") or {}
    ref = m.get("ref") or {}
    stack = m.get("stacking") or {}
    srr = m.get("srr") or {}
    crr = m.get("crr") or {}
    return {
        "ref": pl.get("ref_name"),
        "rule": pl.get("ref_rule", ""),
        "ref_nll": float(ref.get("nll", float("nan"))),
        "stack_nll": float(stack.get("nll", float("nan"))),
        "srr_nll": float(srr.get("nll", float("nan"))),
        "crr_nll": float(crr.get("nll", float("nan"))),
        "U_boot": float(cert.get("U", float("nan"))),
        "mean_D": float(cert.get("mean_D", float("nan"))),
    }


def _tex_legacy_ref_sens() -> str:
    rows = []
    specs = [
        ("Cal-argmin (GBM)", ROOT / "outputs" / "metabric" / "summary.json"),
        ("Legacy LR (cal.)", ROOT / "outputs" / "metabric_lr_ref" / "summary.json"),
        (
            "Legacy LR (uncal.)",
            ROOT / "outputs" / "metabric_lr_uncal_ref" / "summary.json",
        ),
    ]
    for label, path in specs:
        r = _legacy_row(path)
        if r is None:
            continue
        rows.append((label, r))
    if not rows:
        return ""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{METABRIC reference sensitivity: Cal-argmin GBM (canonical) vs.\ "
        r"fixed legacy LR incumbent (calibrated or raw/unisotonic; specialists remain "
        r"isotonic-calibrated). Boot primary $\gamma{=}0.01$; refuse $\Rightarrow$ CRR "
        r"equals ref.}",
        r"\label{tab:legacy_ref_sens}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Ref rule & $L_{\mathrm{ref}}$ & $L_{\mathrm{stack}}$ & $L_{\mathrm{SRR}}$ & "
        r"$L_{\mathrm{CRR}}$ & $\bar D$ & $U_{\mathrm{Boot}}$ & Boot action \\",
        r"\midrule",
    ]
    for label, r in rows:
        action = "pass" if r["U_boot"] < -GAMMA_PRIMARY else "refuse"
        lines.append(
            f"{label} & {r['ref_nll']:.3f} & {r['stack_nll']:.3f} & {r['srr_nll']:.3f} & "
            f"{r['crr_nll']:.3f} & {r['mean_D']:.3f} & {r['U_boot']:.4f} & {action} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "boot_variants_clinical.tex").write_text(_tex_boot_variants_clinical())
    (PAPER / "formal_ni_clinical.tex").write_text(_tex_formal_ni_clinical())
    (PAPER / "cert_d_tail.tex").write_text(_tex_cert_d_tail())
    (PAPER / "d_diagnostics.tex").write_text(_tex_d_diagnostics())
    (PAPER / "formal_required_n.tex").write_text(_tex_formal_required_n())
    (PAPER / "soft_boot_ni.tex").write_text(_tex_soft_boot_ni())
    (PAPER / "legacy_ref_sens.tex").write_text(_tex_legacy_ref_sens())

    import subprocess

    subprocess.run(
        [sys.executable, str(ROOT / "paper" / "merge_appendix_tables.py")],
        check=True,
    )
    (PAPER / "gamma_margin_sweep.tex").write_text(_tex_gamma_margin_sweep())
    (PAPER / "gamma_dca_anchor.tex").write_text(_tex_gamma_dca_anchor())
    (PAPER / "tcga_pfs_sens.tex").write_text(_tex_tcga_pfs_sens())

    man_path = ROOT / "outputs" / "canonical" / "manifest.json"
    if man_path.exists():
        import json

        manifest = json.loads(man_path.read_text())
        (PAPER / "run_manifest.tex").write_text(_tex_run_manifest(manifest))

    print("Synced canonical tables:", PAPER)


if __name__ == "__main__":
    main()
