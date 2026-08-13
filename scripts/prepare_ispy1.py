#!/usr/bin/env python3
"""Join I-SPY1 clinical/outcomes with radiomics; proper RFS censoring at horizon."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.survival import binary_at_horizon

RAW = ROOT / "data" / "imaging" / "ispy1" / "raw"
OUT = ROOT / "data" / "imaging" / "ispy1" / "processed"
CLIN = RAW / "I-SPY-1-All-Patient-Clinical-and-Outcome-Data.xlsx"
RAD = RAW / "ISPY_DataPaper_features.xlsx"
HORIZON_DAYS = 3 * 365.25  # stress cohort: 3y RFS keeps more evaluable cases
DROP_FAMILIES = ("Histogram",)


def _keep_radiomics(col: str) -> bool:
    if col == "SubjectID":
        return False
    parts = str(col).split("_")
    fam = parts[2] if len(parts) > 2 else ""
    return fam not in DROP_FAMILIES


def _ld_traj(row: pd.Series) -> tuple[float, float, float]:
    seq = [
        row.get("MRI LD Baseline"),
        row.get("MRI LD 1-3dAC"),
        row.get("MRI LD InterReg"),
        row.get("MRI LD PreSurg"),
    ]
    vals = [float(v) if pd.notna(v) else np.nan for v in seq]
    present = [v for v in vals if np.isfinite(v)]
    if len(present) < 2:
        return 0.0, 0.0, 0.0
    delta_short = present[1] - present[0]
    delta_long = present[-1] - present[0]
    jumps = [abs(present[i] - present[i - 1]) for i in range(1, len(present))]
    abrupt = max(jumps) if jumps else 0.0
    return float(delta_short), float(delta_long), float(abrupt)


def main() -> None:
    if not CLIN.exists() or not RAD.exists():
        raise SystemExit("missing I-SPY1 tables; run scripts/download_ispy1_tables.py")

    clin = pd.read_excel(CLIN, sheet_name="TCIA Patient Clinical Subset")
    outc = pd.read_excel(CLIN, sheet_name="TCIA Outcomes Subset")
    rad = pd.read_excel(RAD)
    rad_cols = [c for c in rad.columns if _keep_radiomics(c)]

    frame = (
        clin.merge(outc, on="SUBJECTID", how="inner", suffixes=("", "_out"))
        .merge(rad, left_on="SUBJECTID", right_on="SubjectID", how="inner")
    )
    frame = frame.loc[frame["RFS"].notna() & frame["rfs_ind"].notna()].copy()
    # RFS appears in days in the TCIA export (values ≫ 120)
    time = pd.to_numeric(frame["RFS"], errors="coerce").to_numpy()
    event = pd.to_numeric(frame["rfs_ind"], errors="coerce").to_numpy()
    pack = binary_at_horizon(time, event, HORIZON_DAYS)
    frame = frame.loc[pack["evaluable"]].copy()
    frame["time"] = time[pack["evaluable"]]
    frame["event"] = event[pack["evaluable"]]
    frame["y"] = pack["y"][pack["evaluable"]].astype(int)
    frame["ipcw_weight"] = pack["weight"][pack["evaluable"]]
    frame["patient_id"] = frame["SUBJECTID"].astype(int)

    traj = frame.apply(_ld_traj, axis=1, result_type="expand")
    traj.columns = ["delta_short", "delta_long", "abrupt_jump"]
    frame = pd.concat([frame, traj], axis=1)
    frame["disagree"] = 0
    frame["expert_a"] = 0
    frame["expert_b"] = 0
    frame["admission_id"] = np.arange(len(frame))
    frame["time_idx"] = 0

    ehr_cols = [
        "age",
        "ERpos",
        "PgRpos",
        "HR Pos",
        "Her2MostPos",
        "BilateralCa",
        "Laterality",
        "MRI LD Baseline",
        "MRI LD 1-3dAC",
        "MRI LD InterReg",
        "MRI LD PreSurg",
        "delta_short",
        "delta_long",
        "abrupt_jump",
    ]
    ehr_cols = [c for c in ehr_cols if c in frame.columns]
    for c in ehr_cols + rad_cols:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame[ehr_cols] = frame[ehr_cols].fillna(frame[ehr_cols].median(numeric_only=True))
    frame[rad_cols] = frame[rad_cols].fillna(frame[rad_cols].median(numeric_only=True))

    keep = (
        [
            "patient_id",
            "admission_id",
            "time_idx",
            "y",
            "time",
            "event",
            "ipcw_weight",
            "disagree",
            "expert_a",
            "expert_b",
        ]
        + ehr_cols
        + rad_cols
    )
    out = frame[keep].copy()
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "cohort.csv", index=False)
    spec = {
        "source": "ispy1",
        "endpoint": "RFS_event_by_3y",
        "horizon_days": HORIZON_DAYS,
        "n_patients": int(out["patient_id"].nunique()),
        "n_rows": int(len(out)),
        "event_rate": float(out["y"].mean()),
        "n_dropped_censored_pre_horizon": int((~pack["evaluable"]).sum()),
        "ehr_cols": ehr_cols,
        "img_cols": rad_cols,
        "feature_cols": ehr_cols + rad_cols,
        "note": (
            "Small-data / stress cohort with MRI radiomics. "
            "Censored before 3y excluded from binary-at-horizon labels. "
            "Not the primary efficacy cohort."
        ),
        "role": "stress_small_n",
    }
    (OUT / "feature_lists.json").write_text(json.dumps(spec, indent=2))
    print(
        f"I-SPY1 (3y RFS, censoring-aware): n={spec['n_patients']} "
        f"event_rate={spec['event_rate']:.3f} dropped_pre_h={spec['n_dropped_censored_pre_horizon']} "
        f"-> {OUT / 'cohort.csv'}"
    )


if __name__ == "__main__":
    main()
