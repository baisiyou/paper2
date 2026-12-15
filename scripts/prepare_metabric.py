#!/usr/bin/env python3
"""Prepare METABRIC clinical RFS survival cohort (independent of I-SPY1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "imaging" / "metabric" / "raw" / "data_clinical_patient.txt"
OUT = ROOT / "data" / "imaging" / "metabric" / "processed"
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


def main() -> None:
    if not RAW.exists() or RAW.stat().st_size < 1000:
        raise SystemExit(f"missing METABRIC clinical table: {RAW}")
    df = pd.read_csv(RAW, sep="\t", comment="#")
    df["time"] = pd.to_numeric(df["RFS_MONTHS"], errors="coerce")
    df["event"] = df["RFS_STATUS"].map(_status)
    df = df.loc[df["time"].notna() & df["event"].notna()].copy()

    # Horizon labels (evaluable only kept for tabular SRR; weights stored)
    event_by = (df["event"] == 1) & (df["time"] <= HORIZON_MONTHS)
    survived = df["time"] >= HORIZON_MONTHS
    evaluable = event_by | survived
    df = df.loc[evaluable].copy()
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

    # Encode clinical covariates
    num_cols = ["AGE_AT_DIAGNOSIS", "NPI", "LYMPH_NODES_EXAMINED_POSITIVE", "time"]
    cat_cols = [
        "CELLULARITY",
        "CHEMOTHERAPY",
        "ER_IHC",
        "HER2_SNP6",
        "HORMONE_THERAPY",
        "INFERRED_MENOPAUSAL_STATE",
        "CLAUDIN_SUBTYPE",
        "LATERALITY",
        "RADIO_THERAPY",
        "HISTOLOGICAL_SUBTYPE",
        "BREAST_SURGERY",
        "INTCLUST",
        # COHORT is a study-site label, not a deployable clinical input; keep in
        # the table for flow/descriptives but exclude from model features.
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    ehr = []
    for c in num_cols:
        if c == "time":
            continue  # don't leak follow-up time into features
        df[c] = df[c].fillna(df[c].median())
        ehr.append(c)
    for c in cat_cols:
        if c not in df.columns:
            continue
        codes = pd.Categorical(df[c].fillna("MISSING")).codes.astype(float)
        name = f"cat_{c}"
        df[name] = codes
        ehr.append(name)

    # Mild trajectory proxies from NPI / nodes (no imaging): leave EOM flags zero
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
        "source": "metabric",
        "endpoint": f"RFS_event_by_{int(HORIZON_MONTHS)}m",
        "horizon_months": HORIZON_MONTHS,
        "n_patients": int(out.patient_id.nunique()),
        "n_rows": int(len(out)),
        "event_rate": float(out.y.mean()),
        "ehr_cols": ehr,
        "img_cols": [],
        "feature_cols": ehr,
        "note": "Independent clinical survival cohort; no imaging. Censored-before-horizon excluded.",
    }
    (OUT / "feature_lists.json").write_text(json.dumps(spec, indent=2))
    print(
        f"METABRIC: n={spec['n_patients']} event_rate={spec['event_rate']:.3f} "
        f"feats={len(ehr)} -> {OUT / 'cohort.csv'}"
    )


if __name__ == "__main__":
    main()
