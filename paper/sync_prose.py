#!/usr/bin/env python3
"""Generate LaTeX snippets and synth_main table from canonical registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.canonical_registry import write_registry  # noqa: E402

PAPER = ROOT / "paper"
TABLES = PAPER / "tables"


def _tex_synth_main(reg: dict) -> str:
    syn = reg["cohorts"]["Synthetic"]
    m = syn["metrics"]
    gamma = syn["margin_gamma"]
    pass_note = "Boot pass" if syn["boot_pass_config"] == "pass" else "Boot refuse"
    gamma_tex = f"{gamma:g}"
    u_tex = f"{syn['U_boot']:.4f}"
    caption_tail = f"($U_{{\\mathrm{{Boot}}}}\\approx{u_tex}$; action{{=}}{pass_note})."
    cap = (
        r"\caption{Synthetic recoverability ladder (4-way patient split; $N{=}10{,}000$; "
        + f"ref$=$LR; certify $\\gamma{{=}}{gamma_tex}$ in \\texttt{{configs/default.yaml}}). "
        + r"Cert is virgin; \CRR\ is selected iff $U_{\mathrm{Boot}}<-\gamma$ "
        + caption_tail
        + "}"
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        cap,
        r"\label{tab:synth_main}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & NLL$\downarrow$ & Brier & AUROC & note \\",
        r"\midrule",
        f"LR (ref) & {syn['nll_ref']:.3f} & {m['ref']['brier']:.3f} & "
        f"{m['ref']['auroc']:.3f} & --- \\\\",
        f"GBM / MLP & {syn['nll_gbm']:.3f} / {syn['nll_mlp']:.3f} & --- & --- & --- \\\\",
        f"Stacking / MoE & {syn['nll_stacking']:.3f} / {syn['nll_moe']:.3f} & --- & --- & soft \\\\",
        rf"\textbf{{\CRR}} & \textbf{{{syn['nll_crr']:.3f}}} & {m['crr']['brier']:.3f} & "
        f"{m['crr']['auroc']:.3f} & {pass_note} \\\\",
        f"RIC / RIC$^*$ & {syn['nll_ric']:.3f} / {syn['nll_ric_star']:.3f} & --- & --- & --- \\\\",
        f"O3 hindsight & {syn['nll_o3']:.3f} & {m['O3_hindsight']['brier']:.3f} & "
        f"{m['O3_hindsight']['auroc']:.3f} & diagnostic \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _tex_leakage_table() -> str:
    summary_path = ROOT / "outputs" / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}")
    summary = json.loads(summary_path.read_text())
    pl = summary["patient_level"]
    leak = summary.get("admission_level_leaky") or {}
    opp_p = pl.get("opportunity") or {}
    opp_l = leak.get("opportunity") or {}
    d_pat = float(opp_p.get("delta_fs_hat", opp_p.get("delta_fs", 0.0)))
    d_leak = float(opp_l.get("delta_fs_hat", opp_l.get("delta_fs", 0.0)))
    close_pat = 100.0 * float(pl.get("o3_gap_closed_srr") or 0.0)
    close_leak = 100.0 * float(leak.get("o3_gap_closed_srr") or 0.0)
    close_crr = 100.0 * float(pl.get("o3_gap_closed_crr") or 0.0)
    abs_pat = d_pat * close_pat / 100.0
    abs_leak = d_leak * close_leak / 100.0
    cap_abs = (
        rf"Absolute recovered loss $\approx{d_pat:.3f}\times{close_pat:.0f}\%"
        rf"\approx{abs_pat:.3f}$ vs.\ "
        rf"$\approx{d_leak:.3f}\times{close_leak:.0f}\%\approx{abs_leak:.3f}$."
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Leakage negative control on synthetic data ($N{=}10{,}000$ "
        r"patients; each patient has $r{\in}\{1,2\}$ correlated admissions). "
        r"$\Delta_{\mathrm{fs}}$ is the apparent finite-sample budget. "
        r"``RIC gap closed'' uses \emph{uncapped \SRR} (mechanism ablation); "
        r"primary $\gamma{=}0.01$ \CRR\ closure is "
        + f"{close_crr:.0f}\\% on both protocols. "
        + cap_abs
        + "}",
        r"\label{tab:leakage}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Split protocol & Finite-sample $\Delta_{\mathrm{fs}}$ NLL & "
        r"RIC gap closed (uncapped \SRR) \\",
        r"\midrule",
        f"Patient-level (correct) & {d_pat:.3f} & {close_pat:.0f}\\% \\\\",
        f"Admission-level (leaky) & {d_leak:.3f} & {close_leak:.0f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _tex_snippets(reg: dict) -> str:
    p = reg["prose"]
    syn = reg["cohorts"]["Synthetic"]
    ispy = reg["cohorts"]["I-SPY1"]
    lines = [
        r"% Auto-generated from outputs/canonical/registry.json — do not edit by hand.",
        rf"\providecommand{{\CanonicalSynthUboot}}{{{syn['U_boot']:.4f}}}",
        rf"\providecommand{{\CanonicalSynthUbootApprox}}{{{abs(syn['U_boot']):.3f}}}",
        rf"\providecommand{{\CanonicalSynthUformal}}{{{syn['U_formal']:.2f}}}",
        rf"\providecommand{{\CanonicalSynthMargin}}{{{syn['margin_gamma']:.2g}}}",
        rf"\providecommand{{\CanonicalSynthNllCrr}}{{{syn['nll_crr']:.3f}}}",
        rf"\providecommand{{\CanonicalSynthNllRef}}{{{syn['nll_ref']:.3f}}}",
        rf"\providecommand{{\CanonicalSynthNllStack}}{{{syn['nll_stacking']:.3f}}}",
        rf"\providecommand{{\CanonicalSynthNllOThree}}{{{syn['nll_o3']:.3f}}}",
        rf"\providecommand{{\CanonicalMetabricUboot}}{{{reg['cohorts']['METABRIC']['U_boot']:.4f}}}",
        rf"\providecommand{{\CanonicalTcgaUboot}}{{{reg['cohorts']['TCGA-BRCA']['U_boot']:.4f}}}",
        rf"\providecommand{{\CanonicalIspyFoldsPass}}{{{ispy.get('ispy_folds_pass_primary', 0)}}}",
        rf"\providecommand{{\CanonicalIspyNFolds}}{{{ispy.get('ispy_n_folds', 10)}}}",
        rf"\providecommand{{\CanonicalIspyNllRef}}{{{ispy['nll_ref']:.3f}}}",
    ]
    if p.get("synth_delta_hind") is not None:
        lines.append(rf"\providecommand{{\CanonicalSynthDeltaHind}}{{{float(p['synth_delta_hind']):.3f}}}")
    if p.get("synth_delta_pop") is not None:
        lines.append(rf"\providecommand{{\CanonicalSynthDeltaPop}}{{{float(p['synth_delta_pop']):.3f}}}")
    if p.get("synth_delta_info") is not None:
        lines.append(rf"\providecommand{{\CanonicalSynthDeltaInfo}}{{{float(p['synth_delta_info']):.3f}}}")
    if p.get("o3_metabric_frac_seed") is not None:
        frac = float(p["o3_metabric_frac_seed"])
        lines.append(rf"\providecommand{{\CanonicalOThreeFracSeed}}{{{frac:.3f}}}")
        lines.append(rf"\providecommand{{\CanonicalOThreePctSeed}}{{{round(100 * frac):d}}}")
    if p.get("mb_rep_n_seeds") is not None:
        lines += [
            rf"\providecommand{{\CanonicalMbRepNSeeds}}{{{int(p['mb_rep_n_seeds'])}}}",
            rf"\providecommand{{\CanonicalMbRepPPass}}{{{float(p['mb_rep_P_pass']):.2f}}}",
            rf"\providecommand{{\CanonicalMbRepCorr}}{{{float(p['mb_rep_corr']):.2f}}}",
            rf"\providecommand{{\CanonicalMbRepImprovePass}}{{{float(p['mb_rep_improve_pass']):.2f}}}",
            rf"\providecommand{{\CanonicalMbRepImproveFail}}{{{float(p['mb_rep_improve_fail']):.2f}}}",
        ]
        wpass = p.get("mb_rep_wilson_pass") or []
        wfail = p.get("mb_rep_wilson_fail") or []
        if len(wpass) == 2:
            lines.append(
                rf"\providecommand{{\CanonicalMbRepCIPass}}{{{float(wpass[0]):.2f}, {float(wpass[1]):.2f}}}"
            )
        if len(wfail) == 2:
            lines.append(
                rf"\providecommand{{\CanonicalMbRepCIFail}}{{{float(wfail[0]):.2f}, {float(wfail[1]):.2f}}}"
            )
    if p.get("mb_soft_P_pass") is not None:
        lines += [
            rf"\providecommand{{\CanonicalMbSoftPPass}}{{{float(p['mb_soft_P_pass']):.2f}}}",
            rf"\providecommand{{\CanonicalMbSoftImprovePass}}{{{float(p['mb_soft_improve_pass']):.2f}}}",
            rf"\providecommand{{\CanonicalMbSoftImproveFail}}{{{float(p['mb_soft_improve_fail']):.2f}}}",
        ]
        if p.get("mb_soft_corr") is not None:
            lines.append(rf"\providecommand{{\CanonicalMbSoftCorr}}{{{float(p['mb_soft_corr']):.2f}}}")
        if p.get("mb_soft_margin_pass") is not None:
            lines.append(
                rf"\providecommand{{\CanonicalMbSoftMarginPass}}{{{float(p['mb_soft_margin_pass']):.2f}}}"
            )
        if p.get("mb_soft_margin_fail") is not None:
            lines.append(
                rf"\providecommand{{\CanonicalMbSoftMarginFail}}{{{float(p['mb_soft_margin_fail']):.2f}}}"
            )
    if p.get("o3k_metabric_k3_median") is not None:
        lines.append(
            rf"\providecommand{{\CanonicalOThreeKThreeMedian}}{{{float(p['o3k_metabric_k3_median']):.3f}}}"
        )
    if p.get("action_acc_n327") is not None:
        lines += [
            rf"\providecommand{{\CanonicalActionAccMain}}{{{float(p['action_acc_n327']):.3f}}}",
            rf"\providecommand{{\CanonicalActionRefuseMain}}{{{float(p['action_refuse_n327']):.3f}}}",
        ]
        if p.get("action_recall_route_n327") is not None:
            lines.append(
                rf"\providecommand{{\CanonicalActionRouteRecallMain}}{{{float(p['action_recall_route_n327']):.2f}}}"
            )
        if p.get("action_recall_combine_n327") is not None:
            lines.append(
                rf"\providecommand{{\CanonicalActionCombineRecallMain}}{{{float(p['action_recall_combine_n327']):.2f}}}"
            )
        if p.get("action_recall_refuse_n327") is not None:
            lines.append(
                rf"\providecommand{{\CanonicalActionRefuseRecallMain}}{{{float(p['action_recall_refuse_n327']):.2f}}}"
            )
    lines += [
        "",
        rf"% Prose lint anchors: synth_boot={syn['boot_pass_config']}; "
        rf"ispy_folds={ispy.get('ispy_folds_pass_primary')}/{ispy.get('ispy_n_folds')}; "
        rf"mb_rep_n={p.get('mb_rep_n_seeds')}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    reg = write_registry()
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "synth_main.tex").write_text(_tex_synth_main(reg))
    (TABLES / "leakage_control.tex").write_text(_tex_leakage_table())
    (PAPER / "canonical_snippets.tex").write_text(_tex_snippets(reg))
    print(
        "Wrote",
        TABLES / "synth_main.tex",
        TABLES / "leakage_control.tex",
        PAPER / "canonical_snippets.tex",
    )


if __name__ == "__main__":
    main()
