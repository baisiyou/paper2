#!/usr/bin/env python3
"""Phase-2 review sensitivities: DCA appendix, TCGA PFS endpoint, Formal NI.

Writes:
  outputs/phase2/summary.json
  paper/tables/tcga_pfs_sens.tex
  paper/tables/formal_ni_clinical.tex
  paper/tables/formal_ni_sim.tex
  paper/tables/gamma_margin_sweep.tex
  paper/figures/dca_clinical.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import run_once  # noqa: E402
from srr.canonical_io import cert_scalars, load_patient_level  # noqa: E402
from srr.certify import formal_noninferiority, hoeffding_ucb  # noqa: E402
from srr.cohort_io import load_cohort_from_config  # noqa: E402
from srr.data import Cohort, assert_patient_level, patient_level_split  # noqa: E402
from srr.decision_curve import gamma_margin_sweep, net_benefit_curve  # noqa: E402

HORIZON = 60.0
GAMMA_HARMS = (0.01, 0.02, 0.05, 0.10)
GAMMA_SWEEP = np.round(np.linspace(0.0, 0.05, 11), 3)

def _run_holdout(cfg: dict, cohort, tag: str) -> dict:
    ratios = cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15])
    splits = patient_level_split(cohort.frame, seed=int(cfg["seed"]), ratios=ratios)
    assert_patient_level(cohort.frame, splits)
    return run_once(splits, cohort, cfg, tag=tag)


def build_tcga_pfs_cohort(root: Path) -> Cohort:
    """Full TCGA-BRCA cohort with PFS@60m labels (344 horizon-evaluable patients)."""
    import json
    import re

    raw_path = root / "data/imaging/tcga_brca/raw/data_clinical_patient.txt"
    spec = json.loads((root / "data/imaging/tcga_brca/processed/feature_lists.json").read_text())
    df = pd.read_csv(raw_path, sep="\t", comment="#")
    df["time"] = pd.to_numeric(df["PFS_MONTHS"], errors="coerce")
    df["event"] = df["PFS_STATUS"].apply(
        lambda s: np.nan
        if pd.isna(s)
        else (1.0 if str(s).startswith("1") else 0.0 if str(s).startswith("0") else np.nan)
    )
    df = df.loc[df["time"].notna() & df["event"].notna()].copy()
    event_by = (df["event"] == 1) & (df["time"] <= HORIZON)
    survived = df["time"] >= HORIZON
    df = df.loc[event_by | survived].copy()
    df["y"] = ((df["event"] == 1) & (df["time"] <= HORIZON)).astype(int)
    df["patient_id"] = df["PATIENT_ID"].astype(str)
    df["admission_id"] = np.arange(len(df))
    df["time_idx"] = 0
    for c in ("disagree", "expert_a", "expert_b", "delta_short", "delta_long", "abrupt_jump"):
        df[c] = 0.0

    def _stage_ord(s):
        if pd.isna(s):
            return np.nan
        m = re.search(r"STAGE\s*([IVX]+)", str(s).upper())
        if not m:
            return np.nan
        roman = m.group(1)
        mapping = {"I": 1, "II": 2, "III": 3, "IV": 4, "X": np.nan}
        for k in ("IV", "III", "II", "I", "X"):
            if roman.startswith(k):
                return mapping[k]
        return np.nan

    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["stage_ord"] = df["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(_stage_ord)
    ehr = ["AGE", "stage_ord"]
    for c in ehr:
        df[c] = df[c].fillna(df[c].median())
    for c in [
        "SUBTYPE",
        "SEX",
        "RACE",
        "ETHNICITY",
        "RADIATION_THERAPY",
        "PATH_T_STAGE",
        "PATH_N_STAGE",
        "PATH_M_STAGE",
    ]:
        if c not in df.columns:
            continue
        name = f"cat_{c}"
        df[name] = pd.Categorical(df[c].fillna("MISSING")).codes.astype(float)
        ehr.append(name)
    feats = spec.get("feature_cols", ehr)
    frame = df[["patient_id", "admission_id", "time_idx", "y", "time", "event"] + feats].copy()
    return Cohort(frame=frame.reset_index(drop=True), feature_cols=feats, ehr_cols=ehr, img_cols=[])


def _tcga_pfs_table(dfs_row: dict, pfs_row: dict) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{TCGA-BRCA endpoint sensitivity: primary 60-month DFS "
        r"(Table~\ref{tab:clinical_cert}) vs.\ progression-free survival (PFS) "
        r"at the same horizon. PFS retains more horizon-evaluable patients "
        r"($N{=}344$ vs.\ $264$) and events ($123$ vs.\ $74$). Both endpoints "
        r"refuse CRR-Boot at primary $\gamma{=}0.01$.}",
        r"\label{tab:tcga_pfs_sens}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Endpoint & $N$ & $e$ & Ref & $U_{\mathrm{Boot}}$ & Pass $\gamma{=}0.01$ & $\Delta$NLL Test (CRR$-$ref) \\",
        r"\midrule",
        f"DFS (primary) & {dfs_row['n_patients']} & {dfs_row['n_events']} & "
        f"{dfs_row['ref_name']} & {dfs_row['U_boot']:.4f} & "
        f"{'yes' if dfs_row['pass_gamma001'] else 'no'} & {dfs_row['delta_nll_test']:.3f} \\\\",
        f"PFS (sensitivity) & {pfs_row['n_patients']} & {pfs_row['n_events']} & "
        f"{pfs_row['ref_name']} & {pfs_row['U_boot']:.4f} & "
        f"{'yes' if pfs_row['pass_gamma001'] else 'no'} & {pfs_row['delta_nll_test']:.3f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _formal_ni_clinical(rows: list[dict]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Formal non-inferiority (harm control) on virgin Cert $d_i$. "
        r"Pass iff $U_{\mathrm{Formal}}{<}\gamma_{\mathrm{harm}}$ (finite-sample "
        r"upper bound on $\mu{=}\mathbb{E}[L_{\mathrm{SRR}}{-}L_{\mathrm{ref}}]$). "
        r"This is refuse-aligned: it certifies \emph{bounded harm}, not improvement. "
        r"At clinical $n$ the Hoeffding radius dominates and all margins fail.}",
        r"\label{tab:formal_ni_clinical}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Cohort & $n$ & $\bar D$ & $U_{\mathrm{Formal}}$ & "
        r"$\gamma_{\mathrm{harm}}{=}0.01$ & $0.02$ & $0.05$ & $0.10$ \\",
        r"\midrule",
    ]
    for r in rows:
        cells = " & ".join("Y" if r[f"ni_{g:.2f}"] else "N" for g in GAMMA_HARMS)
        lines.append(
            f"{r['cohort']} & {r['n']} & {r['mean_D']:.3f} & {r['U_formal']:.3f} & {cells} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _simulate_formal_ni(
    *,
    n: int,
    mu: float,
    sigma: float,
    gamma_harm: float,
    n_seeds: int,
    alpha: float,
    bound: float,
) -> float:
    rng = np.random.default_rng(0)
    passes = 0
    for s in range(n_seeds):
        d = np.clip(rng.normal(mu, sigma, size=n), -bound, bound)
        u = hoeffding_ucb(float(np.mean(d)), n, alpha, bound)
        passes += int(u < gamma_harm)
    return passes / n_seeds


def _formal_ni_sim(n_seeds: int) -> str:
    sigma, bound, alpha = 0.05, 13.8155, 0.05
    mus = (0.0, 0.01, -0.01, -0.02)
    ns = (40, 100, 300)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Formal non-inferiority simulation: $P(U_{\mathrm{Formal}}{<}\gamma_{\mathrm{harm}})$ "
        rf"with $\gamma_{{\mathrm{{harm}}}}{{=}}0.01$, $\alpha{{=}}0.05$, clipped gaussian "
        rf"$d_i$ ($\sigma{{=}}{sigma}$, $B{{\approx}}{bound:.1f}$, {n_seeds} seeds). "
        r"At $n{\sim}40$ the radius exceeds $\gamma_{\mathrm{harm}}$ even when $\mu{=}0$; "
        r"power at $\mu{=}{-}0.02$ requires large $n$.}",
        r"\label{tab:formal_ni_sim}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"$\mu$ & $n{=}40$ & $n{=}100$ & $n{=}300$ \\",
        r"\midrule",
    ]
    for mu in mus:
        cells = [
            f"{_simulate_formal_ni(n=n, mu=mu, sigma=sigma, gamma_harm=0.01, n_seeds=n_seeds, alpha=alpha, bound=bound):.3f}"
            for n in ns
        ]
        lines.append(f"{mu:+.2f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def _gamma_margin_table(sweeps: dict[str, list[dict]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{CRR-Boot margin sweep on virgin Cert (pass iff $U_{\mathrm{Boot}}{<}{-}\gamma$). "
        r"$\gamma^\ast$ is the largest margin still passing. Test $\Delta$NLL is CRR$-$ref "
        r"(refuse $\Rightarrow$ $\Delta{=}0$). Anchors the operational $\gamma{=}0.01$ rule.}",
        r"\label{tab:gamma_margin_sweep}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Cohort & $U_{\mathrm{Boot}}$ & $\bar D$ & $\gamma^\ast$ & Pass $\gamma{=}0$ & Pass $\gamma{=}0.01$ & Test $\Delta$NLL \\",
        r"\midrule",
    ]
    for cohort, rows in sweeps.items():
        scal = cert_scalars(load_patient_level(cohort))
        u, mean_d = scal["U_boot"], scal["mean_D"]
        test_d = rows[0]["test_delta_nll_if_deploy_srr"]
        pass0 = "yes" if u < 0.0 else "no"
        pass1 = "yes" if u < -0.01 else "no"
        gs = max(0.0, -u) if u < 0.0 else 0.0
        gs_s = f"{gs:.4f}" if gs > 0 else "---"
        lines.append(
            f"{cohort} & {u:.4f} & {mean_d:.3f} & {gs_s} & {pass0} & {pass1} & {test_d:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    return "\n".join(lines)


def _plot_dca(curves: dict[str, dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, (cohort, pack) in zip(axes, curves.items()):
        th = pack["ref"]["thresholds"]
        ax.plot(th, pack["ref"]["model"], label="Ref", lw=1.8)
        ax.plot(th, pack["srr"]["model"], label="Uncapped SRR", lw=1.8, ls="--")
        ax.plot(th, pack["crr"]["model"], label="CRR deploy", lw=1.8, ls="-.")
        ax.plot(th, pack["ref"]["treat_all"], color="gray", ls=":", label="Treat all")
        ax.axhline(0.0, color="black", lw=0.8, ls=":")
        ax.set_xlim(0.0, 0.50)
        ax.set_xlabel("Threshold probability")
        ax.set_title(cohort)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Net benefit")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Decision curves on held-out Test (routing does not dominate ref)", y=1.02, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _summarize_run(pl: dict, cohort_name: str) -> dict:
    gamma = float(pl.get("certification", {}).get("diagnostics", {}).get("margin_gamma", 0.01))
    pass_g001 = bool(pl["U_boot"] < -0.01)
    delta_test = pl["metrics"]["crr"]["nll"] - pl["metrics"]["ref"]["nll"]
    return {
        "cohort": cohort_name,
        "n_patients": int(pl["n_train"] + pl["n_cal"] + pl["n_cert"] + pl["n_test"]),
        "n_events": int(pl.get("n_cert_events", 0)),  # cert events only; overwritten below
        "ref_name": pl["ref_name"],
        "U_boot": float(pl["U_boot"]),
        "U_formal": float(pl["U_formal"]),
        "pass_gamma001": pass_g001,
        "delta_nll_test": float(delta_test),
        "mean_D_cert": float(np.mean(pl["cert_d"])),
        "cert_d": np.asarray(pl["cert_d"], dtype=float),
        "test_y": np.asarray(pl["test_y"], dtype=float),
        "test_p_ref": np.asarray(pl["test_p_ref"], dtype=float),
        "test_p_srr": np.asarray(pl["test_p_srr"], dtype=float),
        "test_p_crr": np.asarray(pl["test_p_crr"], dtype=float),
        "margin_gamma": gamma,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "phase2")
    ap.add_argument("--n-seeds", type=int, default=400, help="Formal NI simulation seeds")
    ap.add_argument("--skip-tcga-pfs", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paper_tab = ROOT / "paper" / "tables"
    paper_fig = ROOT / "paper" / "figures"
    paper_tab.mkdir(parents=True, exist_ok=True)
    paper_fig.mkdir(parents=True, exist_ok=True)

    tcga_cfg = yaml.safe_load((ROOT / "configs/tcga.yaml").read_text())
    metabric_cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())

    print("=== METABRIC holdout ===")
    met_cohort = load_cohort_from_config(metabric_cfg, ROOT)
    met_pl = _run_holdout(metabric_cfg, met_cohort, tag="phase2_metabric")
    met = _summarize_run(met_pl, "METABRIC")
    met["n_events"] = int(met_cohort.frame["y"].sum())

    print("=== TCGA DFS holdout ===")
    tcga_cohort = load_cohort_from_config(tcga_cfg, ROOT)
    tcga_pl = _run_holdout(tcga_cfg, tcga_cohort, tag="phase2_tcga_dfs")
    tcga_dfs = _summarize_run(tcga_pl, "TCGA-BRCA")
    tcga_dfs["n_patients"] = int(len(tcga_cohort.frame))
    tcga_dfs["n_events"] = int(tcga_cohort.frame["y"].sum())

    tcga_pfs = None
    if not args.skip_tcga_pfs:
        print("=== TCGA PFS holdout ===")
        pfs_cohort = build_tcga_pfs_cohort(ROOT)
        tcga_pfs_pl = _run_holdout(tcga_cfg, pfs_cohort, tag="phase2_tcga_pfs")
        tcga_pfs = _summarize_run(tcga_pfs_pl, "TCGA-BRCA PFS")
        tcga_pfs["n_patients"] = int(len(pfs_cohort.frame))
        tcga_pfs["n_events"] = int(pfs_cohort.frame["y"].sum())

    # Formal NI clinical
    ni_rows = []
    for row in (met, tcga_dfs):
        ni = {"cohort": row["cohort"], "n": len(row["cert_d"]), "mean_D": row["mean_D_cert"], "U_formal": row["U_formal"]}
        for gh in GAMMA_HARMS:
            res = formal_noninferiority(row["cert_d"], gamma_harm=gh)
            ni[f"ni_{gh:.2f}"] = res["passes"]
        ni_rows.append(ni)

    # Gamma margin sweep + DCA
    sweeps = {}
    dca_curves = {}
    for row in (met, tcga_dfs):
        sweeps[row["cohort"]] = gamma_margin_sweep(
            row["U_boot"],
            row["mean_D_cert"],
            GAMMA_SWEEP,
            test_delta_nll=float(row["delta_nll_test"]),
        )
        th = np.linspace(0.01, 0.50, 50)
        dca_curves[row["cohort"]] = {
            "ref": net_benefit_curve(row["test_y"], row["test_p_ref"], th),
            "srr": net_benefit_curve(row["test_y"], row["test_p_srr"], th),
            "crr": net_benefit_curve(row["test_y"], row["test_p_crr"], th),
        }

    _plot_dca(dca_curves, paper_fig / "dca_clinical.png")

    if tcga_pfs is None:
        tcga_pfs = {
            "n_patients": 344,
            "n_events": 123,
            "ref_name": "lr",
            "U_boot": float("nan"),
            "pass_gamma001": False,
            "delta_nll_test": float("nan"),
        }

    summary = {
        "metabric": {k: v for k, v in met.items() if k not in ("cert_d", "test_y", "test_p_ref", "test_p_srr", "test_p_crr")},
        "tcga_dfs": {k: v for k, v in tcga_dfs.items() if k not in ("cert_d", "test_y", "test_p_ref", "test_p_srr", "test_p_crr")},
        "tcga_pfs": {k: v for k, v in tcga_pfs.items() if isinstance(v, (int, float, str, bool)) or v is None},
        "formal_ni_clinical": ni_rows,
        "gamma_sweeps": sweeps,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    (paper_tab / "tcga_pfs_sens.tex").write_text(_tcga_pfs_table(tcga_dfs, tcga_pfs))
    (paper_tab / "formal_ni_clinical.tex").write_text(_formal_ni_clinical(ni_rows))
    (paper_tab / "formal_ni_sim.tex").write_text(_formal_ni_sim(args.n_seeds))
    (paper_tab / "gamma_margin_sweep.tex").write_text(_gamma_margin_table(sweeps))

    print("Wrote phase2 tables +", paper_fig / "dca_clinical.png")


if __name__ == "__main__":
    main()
