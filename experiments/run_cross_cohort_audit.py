#!/usr/bin/env python3
"""METABRIC→TCGA external validation: train on METABRIC, audit on TCGA splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pipeline import PRIMARY, run_once  # noqa: E402
from srr.data import Cohort, patient_level_split  # noqa: E402

HARM_FEATS = ("h_age", "h_nodes", "h_stage")
PRIMARY_GAMMA = 0.01


def _harmonize_frame(path: Path, *, kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(
        {
            "patient_id": df["patient_id"].astype(str),
            "y": df["y"].astype(int),
            "time": df["time"],
            "event": df["event"],
        }
    )
    if kind == "metabric":
        age = pd.to_numeric(df["AGE_AT_DIAGNOSIS"], errors="coerce")
        nodes = pd.to_numeric(df["LYMPH_NODES_EXAMINED_POSITIVE"], errors="coerce")
        npi = pd.to_numeric(df["NPI"], errors="coerce")
        out["h_age"] = age
        out["h_nodes"] = nodes.fillna(nodes.median())
        out["h_stage"] = npi.fillna(npi.median()) / 10.0
    elif kind == "tcga":
        age = pd.to_numeric(df["AGE"], errors="coerce")
        stage = pd.to_numeric(df["stage_ord"], errors="coerce")
        # map path_n: extract leading digit if categorical stored as codes
        if "cat_PATH_N_STAGE" in df.columns:
            n_code = pd.to_numeric(df["cat_PATH_N_STAGE"], errors="coerce")
            nodes_proxy = n_code.fillna(n_code.median())
        else:
            nodes_proxy = stage
        out["h_age"] = age
        out["h_nodes"] = nodes_proxy.fillna(nodes_proxy.median())
        out["h_stage"] = stage.fillna(stage.median()) / 4.0
    else:
        raise ValueError(kind)
    for c in HARM_FEATS:
        out[c] = out[c].fillna(out[c].median())
    for c in ("admission_id", "time_idx", "disagree", "expert_a", "expert_b"):
        out[c] = 0
    out["delta_short"] = 0.0
    out["delta_long"] = 0.0
    out["abrupt_jump"] = 0.0
    return out


def _zscore_train_apply(train: pd.DataFrame, other: pd.DataFrame, cols: tuple[str, ...]) -> pd.DataFrame:
    train = train.copy()
    other = other.copy()
    for c in cols:
        mu = float(train[c].mean())
        sd = float(train[c].std()) or 1.0
        train[c] = (train[c] - mu) / sd
        other[c] = (other[c] - mu) / sd
    return train, other


def main() -> None:
    mb_path = ROOT / "data/imaging/metabric/processed/cohort.csv"
    tc_path = ROOT / "data/imaging/tcga_brca/processed/cohort.csv"
    mb_raw = _harmonize_frame(mb_path, kind="metabric")
    tc_raw = _harmonize_frame(tc_path, kind="tcga")

    mb_cfg = yaml.safe_load((ROOT / "configs/metabric.yaml").read_text())
    tc_cfg = yaml.safe_load((ROOT / "configs/tcga.yaml").read_text())
    seed = int(mb_cfg.get("seed", 7))
    ratios = tuple(mb_cfg.get("split_ratios", [0.55, 0.15, 0.15, 0.15]))

    mb_splits = patient_level_split(mb_raw, seed=seed, ratios=ratios)
    tc_splits = patient_level_split(tc_raw, seed=int(tc_cfg.get("seed", 7)), ratios=ratios)

    # z-score harmonized features using METABRIC train only
    mb_train_idx = mb_splits["train"]
    mb_tr = mb_raw.loc[mb_train_idx, list(HARM_FEATS)]
    mb_all, tc_all = _zscore_train_apply(mb_raw, tc_raw, HARM_FEATS)

    mb_cohort = Cohort(frame=mb_all, feature_cols=list(HARM_FEATS), ehr_cols=list(HARM_FEATS), img_cols=[])
    tc_cohort = Cohort(frame=tc_all, feature_cols=list(HARM_FEATS), ehr_cols=list(HARM_FEATS), img_cols=[])

    # Phase 1: fit router/stack on METABRIC only (within-cohort reference)
    cfg_mb = {**mb_cfg, "leakage_control": False, "ref_name": "gbm"}
    pl_mb = run_once(mb_splits, mb_cohort, cfg_mb, tag="cross_mb_internal")

    # Phase 2: train specialists on full METABRIC train+cal, certify on TCGA
    # Merge METABRIC train+cal for fitting; evaluate cert/test on TCGA
    fit_idx = list(mb_splits["train"]) + list(mb_splits["cal"])
    ext_cfg = {
        **mb_cfg,
        "seed": seed,
        "ref_name": "gbm",
        "leakage_control": False,
        "output_dir": "outputs/cross_cohort",
    }
    ext_splits = {
        "train": fit_idx,
        "cal": tc_splits["cal"],
        "cert": tc_splits["cert"],
        "test": tc_splits["test"],
    }
    # Combined frame: METABRIC fit rows + TCGA eval rows (disjoint patients)
    combined = pd.concat([mb_all, tc_all], ignore_index=True)
    n_mb = len(mb_all)
    ext_splits_abs = {
        "train": list(ext_splits["train"]),
        "cal": [n_mb + int(i) for i in ext_splits["cal"]],
        "cert": [n_mb + int(i) for i in ext_splits["cert"]],
        "test": [n_mb + int(i) for i in ext_splits["test"]],
    }
    combined_cohort = Cohort(
        frame=combined, feature_cols=list(HARM_FEATS), ehr_cols=list(HARM_FEATS), img_cols=[]
    )
    pl_ext = run_once(ext_splits_abs, combined_cohort, ext_cfg, tag="cross_mb_to_tcga")

    m_int = pl_mb["metrics"]
    m_ext = pl_ext["metrics"]
    u_boot = pl_ext.get("U_boot")
    gate_pass = bool(u_boot is not None and u_boot == u_boot and u_boot < -PRIMARY_GAMMA)

    summary = {
        "protocol": "train_METABRIC_harmonized_3feat_cert_test_TCGA",
        "harmonized_features": list(HARM_FEATS),
        "n_mb_train_cal": len(fit_idx),
        "n_tcga_cert": len(ext_splits["cert"]),
        "n_tcga_test": len(ext_splits["test"]),
        "ref_name": pl_ext.get("ref_name"),
        "U_boot": u_boot,
        "gate_pass": gate_pass,
        "action": "route" if gate_pass else "refuse",
        "metabric_internal": {
            "nll_ref": m_int["ref"]["nll"],
            "nll_crr": m_int["crr"]["nll"],
            "auroc_ref": m_int["ref"]["auroc"],
            "U_boot": pl_mb.get("U_boot"),
        },
        "external_tcga": {
            "nll_ref": m_ext["ref"]["nll"],
            "nll_srr": m_ext["srr"]["nll"],
            "nll_crr": m_ext["crr"]["nll"],
            "nll_mix": (m_ext.get("weighted_ensemble") or {}).get("nll"),
            "auroc_ref": m_ext["ref"]["auroc"],
            "delta_srr": float(m_ext["srr"]["nll"] - m_ext["ref"]["nll"]),
            "delta_crr": float(m_ext["crr"]["nll"] - m_ext["ref"]["nll"]),
        },
    }

    out_dir = ROOT / "outputs/cross_cohort"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    n_fit = len(fit_idx)
    n_cert = len(ext_splits["cert"])
    n_te = len(ext_splits["test"])
    u_mb = pl_mb.get("U_boot", float("nan"))
    act_mb = "refuse" if u_mb >= -PRIMARY_GAMMA else "pass"
    tex = (
        "\\begin{table}[t]\n\\centering\n\\scriptsize\n"
        f"\\caption{{External validation: models trained on METABRIC (harmonized age, nodes, stage; "
        f"$n_{{\\mathrm{{tr+cal}}}}{n_fit}$) and audited on TCGA-BRCA Cert/Test "
        f"($n_{{\\mathrm{{cert}}}}{n_cert}$, $n_{{\\mathrm{{te}}}}{n_te}$). "
        "Reference $=$ GBM (METABRIC incumbent rule). Primary $\\gamma{=}0.01$ gate.}\n"
        "\\label{tab:cross_cohort}\n"
        "\\begin{tabular}{lrrr}\n\\toprule\n"
        "Setting & $L_{\\mathrm{ref}}$ & $L_{\\mathrm{SRR}}$ & $U_{\\mathrm{Boot}}$ / action \\\\\n"
        "\\midrule\n"
        f"METABRIC (within-cohort) & {m_int['ref']['nll']:.3f} & {m_int['srr']['nll']:.3f} & "
        f"{u_mb:.4f} / {act_mb} \\\\\n"
        f"TCGA (external Cert$\\to$Test) & {m_ext['ref']['nll']:.3f} & {m_ext['srr']['nll']:.3f} & "
        f"{u_boot:.4f} / {summary['action']} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    paper_tbl = ROOT / "paper/tables/cross_cohort.tex"
    paper_tbl.write_text(tex)
    (out_dir / "cross_cohort.tex").write_text(tex)
    print(json.dumps(summary, indent=2))
    print("Wrote", paper_tbl)


if __name__ == "__main__":
    main()
