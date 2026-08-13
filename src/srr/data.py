"""Synthetic multimodal cohort with planted recoverable failure modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass
class Cohort:
    frame: pd.DataFrame
    feature_cols: list
    ehr_cols: list
    img_cols: list
    label_col: str = "y"
    patient_col: str = "patient_id"
    admission_col: str = "admission_id"


def generate_synthetic_cohort(
    n_patients: int = 10000,
    seed: int = 7,
    admissions_per_patient: Tuple[int, int] = (1, 2),
) -> Cohort:
    rng = np.random.default_rng(seed)
    rows = []
    admission_id = 0

    for pid in range(n_patients):
        n_adm = int(rng.integers(admissions_per_patient[0], admissions_per_patient[1] + 1))
        age = rng.normal(58, 11)
        stage = int(rng.choice([0, 1, 2, 3], p=[0.42, 0.35, 0.17, 0.06]))
        her2 = float(rng.random() < 0.15)

        u = rng.random()
        # Massive recoverable regions
        tree_specialist_slice = u < 0.34
        traj_conflict_slice = (u >= 0.34) and (u < 0.54)
        abrupt_slice = (u >= 0.54) and (u < 0.66)
        linear_specialist_slice = (u >= 0.66) and (u < 0.78)
        expert_noise_slice = (u >= 0.78) and (u < 0.86)

        for t in range(n_adm):
            nodes = max(0.0, 0.4 * stage + rng.normal(0, 0.4))
            er_pos = float(rng.random() < 0.7)
            ki67 = float(np.clip(rng.normal(10 + 5 * stage, 6), 1, 70))
            marker = float(np.clip(12 + 4 * stage + rng.normal(0, 3), 0, 80))
            b1 = float(rng.random() < 0.5)
            b2 = float(rng.random() < 0.5)

            if traj_conflict_slice:
                delta_long = float(rng.choice([-3.0, -2.0, 2.0, 3.0]))
                delta_short = float(-1.5 * delta_long)
            else:
                delta_long = float(0.5 * stage + rng.normal(0, 0.4))
                delta_short = float(delta_long + rng.normal(0, 0.3))

            abrupt = 0.0
            if abrupt_slice and (t == n_adm - 1 or n_adm == 1):
                abrupt = float(rng.uniform(28, 55))
                marker = min(95.0, marker + abrupt)

            size_mm = float(np.clip(rng.normal(9 + 4 * stage, 3.5), 2, 60))
            margin_irreg = float(np.clip(rng.normal(0.22 + 0.1 * stage, 0.07), 0, 1))
            density = float(rng.uniform(0, 1))
            birads = int(np.clip(round(2 + 0.45 * stage + rng.normal(0, 0.35)), 1, 5))

            expert_a = int(stage >= 2)
            expert_b = expert_a
            if expert_noise_slice and rng.random() < 0.7:
                expert_b = 1 - expert_a
            disagree = int(expert_a != expert_b)

            if tree_specialist_slice:
                logit = -0.4 + 3.2 * float(b1 != b2) + rng.normal(0, 0.1)
            elif traj_conflict_slice:
                logit = -2.0 + 1.1 * delta_long + rng.normal(0, 0.1)
            elif abrupt_slice:
                logit = -2.8 + 0.3 * stage + 0.06 * abrupt + rng.normal(0, 0.1)
            elif linear_specialist_slice:
                logit = (
                    -3.0
                    + 0.07 * (age - 55)
                    + 0.8 * stage
                    + 0.045 * ki67
                    + 0.05 * size_mm
                    + rng.normal(0, 0.08)
                )
            elif expert_noise_slice:
                logit = -2.4 + 0.3 * stage + rng.normal(0, 1.3)
            else:
                logit = (
                    -2.7
                    + 0.02 * (age - 55)
                    + 0.5 * stage
                    + 0.35 * her2
                    + 0.02 * ki67
                    + 0.02 * size_mm
                    + 0.5 * margin_irreg
                    + rng.normal(0, 0.15)
                )

            p = 1 / (1 + np.exp(-logit))
            y = int(rng.random() < p)

            rows.append(
                {
                    "patient_id": pid,
                    "admission_id": admission_id,
                    "time_idx": t,
                    "age": age,
                    "stage": stage,
                    "her2": her2,
                    "nodes": nodes,
                    "er_pos": er_pos,
                    "ki67": ki67,
                    "marker": marker,
                    "delta_short": delta_short,
                    "delta_long": delta_long,
                    "abrupt_jump": abrupt,
                    "size_mm": size_mm,
                    "margin_irreg": margin_irreg,
                    "density": density,
                    "birads": birads,
                    "b1": b1,
                    "b2": b2,
                    "expert_a": expert_a,
                    "expert_b": expert_b,
                    "disagree": disagree,
                    "tree_slice": int(tree_specialist_slice),
                    "linear_slice": int(linear_specialist_slice),
                    "traj_slice": int(traj_conflict_slice),
                    "abrupt_slice": int(abrupt_slice),
                    "noise_slice": int(expert_noise_slice),
                    "p_true": p,
                    "y": y,
                }
            )
            admission_id += 1

    frame = pd.DataFrame(rows)
    ehr_cols = [
        "age",
        "stage",
        "her2",
        "nodes",
        "er_pos",
        "ki67",
        "marker",
        "delta_short",
        "delta_long",
        "abrupt_jump",
        "b1",
        "b2",
    ]
    img_cols = ["size_mm", "margin_irreg", "density", "birads"]
    return Cohort(
        frame=frame,
        feature_cols=ehr_cols + img_cols,
        ehr_cols=ehr_cols,
        img_cols=img_cols,
    )


def patient_level_split(
    frame: pd.DataFrame,
    patient_col: str = "patient_id",
    ratios: Tuple[float, ...] = (0.55, 0.15, 0.15, 0.15),
    seed: int = 7,
) -> Dict[str, np.ndarray]:
    """Patient-disjoint split.

    Default 4-way: train / cal / cert / test.
    - train: fit baselines + router
    - cal:  calibration, subgroup screen, ensembles, RIC budget (tuning)
    - cert: certification only (never used for fitting / tuning)
    - test: final evaluation

    Legacy 3-tuple (train, val, test) is still accepted; ``val`` is treated as
    a combined cal+cert sink (discouraged for CRR).
    """
    rng = np.random.default_rng(seed)
    patients = frame[patient_col].drop_duplicates().to_numpy().copy()
    rng.shuffle(patients)
    n = len(patients)
    if len(ratios) == 3:
        n_train = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        train_p = set(patients[:n_train].tolist())
        val_p = set(patients[n_train : n_train + n_val].tolist())
        test_p = set(patients[n_train + n_val :].tolist())
        assert train_p.isdisjoint(val_p) and train_p.isdisjoint(test_p) and val_p.isdisjoint(test_p)
        return {
            "train": frame.index[frame[patient_col].isin(train_p)].to_numpy(),
            "val": frame.index[frame[patient_col].isin(val_p)].to_numpy(),
            "cal": frame.index[frame[patient_col].isin(val_p)].to_numpy(),
            "cert": frame.index[frame[patient_col].isin(val_p)].to_numpy(),
            "test": frame.index[frame[patient_col].isin(test_p)].to_numpy(),
        }

    if len(ratios) != 4:
        raise ValueError(f"ratios must have length 3 or 4, got {len(ratios)}")
    cuts = np.cumsum([int(r * n) for r in ratios[:3]])
    # ensure nonempty where possible
    cuts = np.minimum(cuts, n - 1)
    for i in range(1, len(cuts)):
        cuts[i] = max(cuts[i], cuts[i - 1] + (1 if n >= 4 else 0))
    train_p = set(patients[: cuts[0]].tolist())
    cal_p = set(patients[cuts[0] : cuts[1]].tolist())
    cert_p = set(patients[cuts[1] : cuts[2]].tolist())
    test_p = set(patients[cuts[2] :].tolist())
    parts = [train_p, cal_p, cert_p, test_p]
    for i in range(4):
        for j in range(i + 1, 4):
            assert parts[i].isdisjoint(parts[j]), "patient leak across splits"
    return {
        "train": frame.index[frame[patient_col].isin(train_p)].to_numpy(),
        "cal": frame.index[frame[patient_col].isin(cal_p)].to_numpy(),
        "cert": frame.index[frame[patient_col].isin(cert_p)].to_numpy(),
        "test": frame.index[frame[patient_col].isin(test_p)].to_numpy(),
        # alias: val == cal (tuning sink); never use for certification
        "val": frame.index[frame[patient_col].isin(cal_p)].to_numpy(),
    }


def admission_level_split(
    frame: pd.DataFrame,
    ratios: Tuple[float, ...] = (0.55, 0.15, 0.15, 0.15),
    seed: int = 7,
) -> Dict[str, np.ndarray]:
    """Admission-level (leaky) split; same ratio conventions as patient_level_split."""
    rng = np.random.default_rng(seed)
    idx_all = frame.index.to_numpy().copy()
    rng.shuffle(idx_all)
    n = len(idx_all)
    if len(ratios) == 3:
        n_train = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        return {
            "train": idx_all[:n_train],
            "val": idx_all[n_train : n_train + n_val],
            "cal": idx_all[n_train : n_train + n_val],
            "cert": idx_all[n_train : n_train + n_val],
            "test": idx_all[n_train + n_val :],
        }
    cuts = np.cumsum([int(r * n) for r in ratios[:3]])
    cuts = np.minimum(cuts, n - 1)
    for i in range(1, len(cuts)):
        cuts[i] = max(cuts[i], cuts[i - 1] + (1 if n >= 4 else 0))
    return {
        "train": idx_all[: cuts[0]],
        "cal": idx_all[cuts[0] : cuts[1]],
        "cert": idx_all[cuts[1] : cuts[2]],
        "test": idx_all[cuts[2] :],
        "val": idx_all[cuts[0] : cuts[1]],
    }


def assert_patient_level(
    frame: pd.DataFrame, splits: Dict[str, np.ndarray], patient_col: str = "patient_id"
) -> None:
    keys = [k for k in ("train", "cal", "cert", "test", "val") if k in splits]
    sets = {k: set(frame.loc[v, patient_col].unique()) for k, v in splits.items() if k in keys}
    # Always enforce train/test disjointness
    assert sets["train"].isdisjoint(sets["test"])
    if "cal" in sets and "cert" in sets:
        assert sets["train"].isdisjoint(sets["cal"])
        assert sets["train"].isdisjoint(sets["cert"])
        assert sets["cal"].isdisjoint(sets["cert"])
        assert sets["cal"].isdisjoint(sets["test"])
        assert sets["cert"].isdisjoint(sets["test"])
    elif "val" in sets:
        assert sets["train"].isdisjoint(sets["val"])
        assert sets["val"].isdisjoint(sets["test"])


def patient_stratified_kfold(
    frame: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 7,
    patient_col: str = "patient_id",
    label_col: str = "y",
    cal_frac_of_dev: float = 0.25,
    cert_frac_of_dev: float = 0.25,
) -> list:
    """Patient-level stratified folds with clean Cert.

    Non-test patients are split into train / cal / cert (disjoint).
    ``val`` is an alias of ``cal``.
    """
    from sklearn.model_selection import StratifiedKFold

    patients = (
        frame.groupby(patient_col, as_index=False)[label_col]
        .max()
        .sort_values(patient_col)
        .reset_index(drop=True)
    )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for fold_i, (tr_va_idx, te_idx) in enumerate(
        skf.split(patients[patient_col], patients[label_col])
    ):
        tr_va = patients.loc[tr_va_idx].reset_index(drop=True)
        te_p = set(patients.loc[te_idx, patient_col])
        rng = np.random.default_rng(seed + 17 * fold_i)
        train_p, cal_p, cert_p = set(), set(), set()
        for yv in sorted(tr_va[label_col].unique()):
            ids = tr_va.loc[tr_va[label_col] == yv, patient_col].to_numpy().copy()
            rng.shuffle(ids)
            n = len(ids)
            if n == 1:
                train_p.update(ids)
                continue
            n_cert = max(1, int(round(cert_frac_of_dev * n))) if n >= 3 else 0
            n_cal = max(1, int(round(cal_frac_of_dev * n))) if n >= 3 else max(1, n // 3)
            # leave at least one for train when possible
            while n_cert + n_cal >= n and (n_cert + n_cal) > 0:
                if n_cert >= n_cal and n_cert > 0:
                    n_cert -= 1
                elif n_cal > 0:
                    n_cal -= 1
                else:
                    break
            cert_p.update(ids[:n_cert])
            cal_p.update(ids[n_cert : n_cert + n_cal])
            train_p.update(ids[n_cert + n_cal :])
        folds.append(
            {
                "train": frame.index[frame[patient_col].isin(train_p)].to_numpy(),
                "cal": frame.index[frame[patient_col].isin(cal_p)].to_numpy(),
                "cert": frame.index[frame[patient_col].isin(cert_p)].to_numpy(),
                "val": frame.index[frame[patient_col].isin(cal_p)].to_numpy(),
                "test": frame.index[frame[patient_col].isin(te_p)].to_numpy(),
            }
        )
    return folds
