#!/usr/bin/env python3
"""Prepare TCGA-BRCA PanCan clinical DFS/PFS survival cohort."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "imaging" / "tcga_brca" / "raw" / "data_clinical_patient.txt"
OUT = ROOT / "data" / "imaging" / "tcga_brca" / "processed"
HORIZON_MONTHS = 60.0


def _status(s):
    if pd.isna(s):
        return np.nan
    t = str(s)
    if t.startswith("1"):
        return 1.0
    if t.startswith("0"):
        return 0.0
    return np.nan


def _stage_ord(s):
    if pd.isna(s):
        return np.nan
    t = str(s).upper()
    m = re.search(r"STAGE\s*([IVX]+)", t)
    if not m:
        return np.nan
    roman = m.group(1)
    mapping = {"I": 1, "II": 2, "III": 3, "IV": 4, "X": np.nan}
    # prefer longest match
    for k in ("IV", "III", "II", "I", "X"):
        if roman.startswith(k):
            return mapping[k]
    return np.nan


def main() -> None:
    if not RAW.exists() or RAW.stat().st_size < 1000:
        raise SystemExit(f"missing TCGA clinical table: {RAW}")
    df = pd.read_csv(RAW, sep="\t", comment="#")
    # Prefer DFS; fall back to PFS
    if df["DFS_MONTHS"].notna().sum() > 200:
        df["time"] = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
        df["event"] = df["DFS_STATUS"].map(_status)
        endpoint = "DFS"
    else:
        df["time"] = pd.to_numeric(df["PFS_MONTHS"], errors="coerce")
        df["event"] = df["PFS_STATUS"].map(_status)
        endpoint = "PFS"
    df = df.loc[df["time"].notna() & df["event"].notna()].copy()
    event_by = (df["event"] == 1) & (df["time"] <= HORIZON_MONTHS)
    survived = df["time"] >= HORIZON_MONTHS
    df = df.loc[event_by | survived].copy()
    df["y"] = ((df["event"] == 1) & (df["time"] <= HORIZON_MONTHS)).astype(int)
    df["patient_id"] = df["PATIENT_ID"].astype(str)
    df["admission_id"] = np.arange(len(df))
    df["time_idx"] = 0
    df["disagree"] = 0
    df["expert_a"] = 0
    df["expert_b"] = 0
    df["delta_short"] = 0.0
    df["delta_long"] = 0.0
    df["abrupt_jump"] = 0.0

    df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
    df["stage_ord"] = df["AJCC_PATHOLOGIC_TUMOR_STAGE"].map(_stage_ord)
    ehr = ["AGE", "stage_ord"]
    for c in ehr:
        df[c] = df[c].fillna(df[c].median())
    for c in ["SUBTYPE", "SEX", "RACE", "ETHNICITY", "RADIATION_THERAPY", "PATH_T_STAGE", "PATH_N_STAGE", "PATH_M_STAGE"]:
        if c not in df.columns:
            continue
        name = f"cat_{c}"
        df[name] = pd.Categorical(df[c].fillna("MISSING")).codes.astype(float)
        ehr.append(name)

    keep = [
        "patient_id",
        "admission_id",
        "time_idx",
        "y",
        "time",
        "event",
        "disagree",
        "expert_a",
        "expert_b",
        "delta_short",
        "delta_long",
        "abrupt_jump",
    ] + ehr
    out = df[keep].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "cohort.csv", index=False)
    spec = {
        "source": "tcga_brca",
        "endpoint": f"{endpoint}_event_by_{int(HORIZON_MONTHS)}m",
        "horizon_months": HORIZON_MONTHS,
        "n_patients": int(out.patient_id.nunique()),
        "n_rows": int(len(out)),
        "event_rate": float(out.y.mean()),
        "ehr_cols": ehr,
        "img_cols": [],
        "feature_cols": ehr,
        "note": "Independent TCGA-BRCA clinical survival cohort; no imaging.",
    }
    (OUT / "feature_lists.json").write_text(json.dumps(spec, indent=2))
    print(
        f"TCGA-BRCA ({endpoint}): n={spec['n_patients']} event_rate={spec['event_rate']:.3f} "
        f"feats={len(ehr)} -> {OUT / 'cohort.csv'}"
    )


if __name__ == "__main__":
    main()
