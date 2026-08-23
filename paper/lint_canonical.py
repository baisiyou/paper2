#!/usr/bin/env python3
"""Fail if paper tables/prose drift from outputs/canonical/registry.json."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.canonical_io import load_patient_level  # noqa: E402
from srr.canonical_registry import write_registry  # noqa: E402

PAPER = ROOT / "paper"
TABLES = PAPER / "tables"
FIG = PAPER / "figures"
TOL = 0.002
PRIMARY_GAMMA = 0.01

REQUIRED_MACROS = (
    "CanonicalSynthUboot",
    "CanonicalSynthNllCrr",
    "CanonicalSynthNllRef",
    "CanonicalIspyNllRef",
    "CanonicalMbRepCorr",
    "CanonicalOThreeFracSeed",
    "CanonicalOThreePctSeed",
)


def _f(s: str) -> float:
    return float(s)


def _lint_synthetic_triad(reg: dict, errs: list[str]) -> None:
    """Figure 2, Table 2 (strong_ref), Table 4 (synth_main) must match registry."""
    syn = reg["cohorts"]["Synthetic"]
    syn_crr = f"{syn['nll_crr']:.3f}"
    syn_ref = f"{syn['nll_ref']:.3f}"
    syn_u = f"{syn['U_boot']:.4f}"

    synth_tex = (TABLES / "synth_main.tex").read_text()
    strong_tex = (TABLES / "strong_ref_synth.tex").read_text()

    for val, label in ((syn_u, "U_boot"), (syn_crr, "CRR NLL"), (syn_ref, "ref NLL")):
        if val not in synth_tex:
            errs.append(f"synth_main.tex missing canonical {label} {val}")
    if syn_crr not in strong_tex or syn_ref not in strong_tex:
        errs.append("strong_ref_synth.tex weak_lr row != canonical Synthetic metrics")
    if "0.585" in strong_tex:
        errs.append("strong_ref_synth.tex stale CRR 0.585")

    sidecar = FIG / "loss_ladder.json"
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        for key, want in (("crr_nll", syn_crr), ("ref_nll", syn_ref)):
            got = f"{float(meta[key]):.3f}"
            if got != want:
                errs.append(f"loss_ladder.json {key}={got} != canonical {want}")
    else:
        errs.append("missing figures/loss_ladder.json")


def lint_tables(reg: dict) -> list[str]:
    errs: list[str] = []
    syn = reg["cohorts"]["Synthetic"]

    if abs(float(syn["margin_gamma"]) - PRIMARY_GAMMA) > 1e-9:
        errs.append(
            f"Synthetic margin_gamma={syn['margin_gamma']} != primary {PRIMARY_GAMMA}"
        )
    if syn.get("boot_pass_primary") == "pass":
        errs.append("Synthetic must refuse primary γ=0.01 gate (boot_pass_primary=pass)")

    _lint_synthetic_triad(reg, errs)

    tcga = reg["cohorts"]["TCGA-BRCA"]
    tex = (TABLES / "tcga_gbm_ref.tex").read_text()
    m = re.search(r"Fixed LR incumbent & lr & ([0-9.]+)", tex)
    if not m:
        m = re.search(r"Cal-argmin & lr & ([0-9.]+)", tex)
    if m and abs(_f(m.group(1)) - tcga["U_boot"]) > TOL:
        errs.append(
            f"tcga_gbm_ref.tex U_boot={m.group(1)} != canonical {tcga['U_boot']:.4f}"
        )
    cert = (TABLES / "clinical_cert.tex").read_text()
    m2 = re.search(r"TCGA-BRCA & \d+ & [^&]+ & ([0-9.]+)", cert)
    if m2 and abs(_f(m2.group(1)) - tcga["U_boot"]) > TOL:
        errs.append(
            f"clinical_cert.tex TCGA U_boot={m2.group(1)} != canonical {tcga['U_boot']:.4f}"
        )
    ispy = reg["cohorts"]["I-SPY1"]
    n_ok = ispy.get("ispy_folds_pass_primary", 0)
    n_f = ispy.get("ispy_n_folds", 10)
    if f"{n_ok}/{n_f}" not in cert:
        errs.append(f"clinical_cert.tex missing ispy fold count {n_ok}/{n_f}")

    snippets = (PAPER / "canonical_snippets.tex").read_text()
    for macro in REQUIRED_MACROS:
        if macro not in snippets:
            errs.append(f"canonical_snippets.tex missing macro {macro}")

    mb = reg.get("metabric_repeats")
    if mb is None:
        errs.append("registry missing metabric_repeats block")
    else:
        mb_tex = (TABLES / "metabric_repeats.tex").read_text()
        low = mb_tex.lower()
        if "never gated" not in low:
            errs.append("metabric_repeats.tex missing ungated SRR outcome caption")
        if "gated crr" not in low:
            errs.append("metabric_repeats.tex missing gated-CRR tautology warning")
        if "P(\\Delta_{\\mathrm{Test}}{<}0\\mid\\mathrm{fail})=0" in mb_tex.replace(" ", ""):
            errs.append("metabric_repeats.tex still has tautological gated-CRR fail row")
        corr = f"{float(mb['corr_cert_meanD_delta_srr']):.2f}"
        if corr not in mb_tex and f"{float(mb['corr_cert_meanD_delta_srr']):.3f}" not in mb_tex:
            errs.append(f"metabric_repeats.tex corr != registry {corr}")

    soft_path = TABLES / "metabric_soft_repeats.tex"
    mb_soft = reg.get("metabric_soft_repeats")
    if mb_soft is None:
        errs.append("registry missing metabric_soft_repeats block")
    elif not soft_path.exists():
        errs.append("missing tables/metabric_soft_repeats.tex")
    else:
        st = soft_path.read_text()
        if "soft" not in st.lower():
            errs.append("metabric_soft_repeats.tex missing soft gate caption")
        pp = mb_soft.get("P_soft_gate_pass")
        if pp is not None and f"{float(pp):.3f}"[:4] not in st and f"{float(pp):.2f}" not in st:
            errs.append("metabric_soft_repeats.tex P_soft_gate_pass drift")

    o3k_path = TABLES / "o3_k_sens.tex"
    if not o3k_path.exists():
        errs.append("missing tables/o3_k_sens.tex")
    elif reg.get("o3_k_sens") is None:
        errs.append("registry missing o3_k_sens block")

    ar_path = TABLES / "action_recovery.tex"
    if not ar_path.exists():
        errs.append("missing tables/action_recovery.tex")
    elif reg.get("action_recovery") is None:
        errs.append("registry missing action_recovery block")
    elif not (FIG / "action_recovery.png").exists():
        errs.append("missing figures/action_recovery.png")

    if not (PAPER / "appendix_experiments.tex").exists():
        errs.append("missing appendix_experiments.tex")
    elif "appendix_experiments" not in (PAPER / "main.tex").read_text():
        errs.append("main.tex missing \\input{appendix_experiments}")

    main = (PAPER / "main.tex").read_text()
    for macro in REQUIRED_MACROS:
        if f"\\{macro}" not in main:
            errs.append(f"main.tex missing prose macro \\{macro}")
    if "UNIDENTIFIED" not in main:
        errs.append("main.tex missing UNIDENTIFIED regime definition")
    if "REFUSE $\\neq$" not in main and "REFUSE $\\ne$" not in main:
        errs.append("main.tex missing REFUSE vs population KEEP distinction")
    for stale in ("-0.016", "0.727", "0.585"):
        if stale in main:
            errs.append(f"main.tex stale number {stale}")
    if re.search(r"1/10.*fold", main, re.I):
        errs.append("main.tex stale I-SPY 1/10 folds")
    prose_bans = [
        ("Boot enrichment", "main.tex still claims Boot enrichment"),
        ("concrete superiority-vs-NI asymmetry", "main.tex still claims superiority-vs-NI asymmetry"),
        ("untrustworthy", "main.tex still uses 'untrustworthy'"),
        ("tail artifact", "main.tex still uses 'tail artifact'"),
        ("lucky strong reference", "main.tex stale TCGA lucky-reference prose"),
        ("85\\%", "main.tex stale leakage 85% closure"),
        ("explained by the seed null", "main.tex O3 'explained by' wording"),
        ("CRR (Boot pass)", "main.tex stale CRR Boot pass label"),
    ]
    for needle, msg in prose_bans:
        if needle in main:
            errs.append(msg)
    sidecar = FIG / "loss_ladder.json"
    if sidecar.exists():
        meta = json.loads(sidecar.read_text())
        if meta.get("crr_certified") and "refuse" not in str(meta.get("crr_label", "")).lower():
            errs.append("loss_ladder.json CRR labeled pass but synthetic should refuse")
        if "Boot pass" in str(meta.get("crr_label", "")):
            errs.append("loss_ladder.json stale CRR Boot pass label")

    if "Cal-best" in (TABLES / "clinical_main.tex").read_text():
        errs.append("clinical_main.tex still uses deprecated label Cal-best")
    if "Cal argmin" not in (TABLES / "clinical_main.tex").read_text():
        errs.append("clinical_main.tex missing Cal argmin label")

    if not (FIG / "loss_ladder.png").exists():
        errs.append("missing figures/loss_ladder.png")

    ric = (TABLES / "ric_partition_clinical.tex").read_text()
    if "negative $=$ partition oracle beats ref" in ric:
        errs.append("ric_partition_clinical.tex caption sign still inverted")
    if "hard oracle" in ric.lower():
        errs.append("ric_partition_clinical.tex still uses 'hard oracle' label")

    tcga_tex = (TABLES / "tcga_gbm_ref.tex").read_text()
    if "Default uses Cal-argmin (LR)" in tcga_tex:
        errs.append("tcga_gbm_ref.tex caption still says Cal-argmin default")
    leak_path = TABLES / "leakage_control.tex"
    if leak_path.exists():
        leak_tex = leak_path.read_text()
        if "85\\%" in leak_tex or "48\\%" in leak_tex:
            errs.append("leakage_control.tex stale closure percentages")
    else:
        errs.append("missing tables/leakage_control.tex")

    return errs


def main() -> None:
    reg = write_registry()
    errs = lint_tables(reg)
    if errs:
        print("CANONICAL LINT FAILED:")
        for e in errs:
            print(" ", e)
        sys.exit(1)
    print("Canonical lint OK:", ROOT / "outputs" / "canonical" / "registry.json")


if __name__ == "__main__":
    main()
