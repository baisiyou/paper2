"""Load fused EHR + exported imaging features into a Cohort."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .data import Cohort


EOM_OPTIONAL = ("delta_short", "delta_long", "abrupt_jump", "disagree", "expert_a", "expert_b")


def _ensure_eom_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for c in EOM_OPTIONAL:
        if c not in frame.columns:
            frame[c] = 0.0
    if "admission_id" not in frame.columns:
        frame["admission_id"] = np.arange(len(frame))
    if "time_idx" not in frame.columns:
        frame["time_idx"] = 0
    return frame


def load_fused_csv(
    path: Path,
    feature_cols: Iterable[str] | None = None,
    ehr_cols: Iterable[str] | None = None,
    img_cols: Iterable[str] | None = None,
    label_col: str = "y",
    patient_col: str = "patient_id",
) -> Cohort:
    frame = pd.read_csv(path)
    if patient_col != "patient_id" and "patient_id" not in frame.columns:
        frame = frame.rename(columns={patient_col: "patient_id"})
    if label_col != "y" and "y" not in frame.columns:
        frame = frame.rename(columns={label_col: "y"})
    frame = _ensure_eom_columns(frame)
    meta = {
        "patient_id",
        "admission_id",
        "time_idx",
        "y",
        "p_true",
        "expert_a",
        "expert_b",
        "disagree",
        "tree_slice",
        "linear_slice",
        "traj_slice",
        "abrupt_slice",
        "noise_slice",
    }
    if feature_cols is None:
        feature_cols = [
            c
            for c in frame.columns
            if c not in meta and pd.api.types.is_numeric_dtype(frame[c])
        ]
    feature_cols = list(feature_cols)
    ehr_cols = list(ehr_cols) if ehr_cols is not None else []
    img_cols = list(img_cols) if img_cols is not None else [c for c in feature_cols if c not in ehr_cols]
    return Cohort(
        frame=frame,
        feature_cols=feature_cols,
        ehr_cols=ehr_cols,
        img_cols=img_cols,
    )


def load_cohort_from_config(cfg: dict, root: Path) -> Cohort:
    source = cfg.get("source", "synthetic")
    if source == "synthetic":
        from .data import generate_synthetic_cohort

        return generate_synthetic_cohort(
            n_patients=int(cfg.get("n_patients", 10000)),
            seed=int(cfg.get("seed", 7)),
        )
    if source in {"csv", "clinical", "ispy1", "metabric", "tcga_brca", "tcga"}:
        path = root / cfg["cohort_csv"]
        lists = cfg.get("feature_lists")
        ehr, img = [], []
        if lists:
            spec = json.loads((root / lists).read_text())
            ehr = spec.get("ehr_cols", [])
            img = spec.get("img_cols", [])
            feats = spec.get("feature_cols", ehr + img)
        else:
            feats = cfg.get("feature_cols")
            ehr = cfg.get("ehr_cols", [])
            img = cfg.get("img_cols", [])
        return load_fused_csv(
            path,
            feature_cols=feats,
            ehr_cols=ehr,
            img_cols=img,
            label_col=cfg.get("label_col", "y"),
            patient_col=cfg.get("patient_col", "patient_id"),
        )
    raise ValueError(f"unknown source: {source}")
