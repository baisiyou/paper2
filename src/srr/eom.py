"""Error Opportunity Map features and systematic-error subgroup screening."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _col(frame: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name in frame.columns:
        return pd.to_numeric(frame[name], errors="coerce").fillna(default).to_numpy()
    return np.full(len(frame), default, dtype=float)


def build_eom_features(
    frame: pd.DataFrame,
    probs: Dict[str, np.ndarray],
    ref_name: str,
) -> pd.DataFrame:
    p_mat = np.column_stack([probs[k] for k in sorted(probs)])
    p_ref = probs[ref_name]
    entropy = -(
        p_ref * np.log(np.clip(p_ref, 1e-6, 1))
        + (1 - p_ref) * np.log(np.clip(1 - p_ref, 1e-6, 1))
    )
    cross_var = p_mat.var(axis=1)

    ds = _col(frame, "delta_short")
    dl = _col(frame, "delta_long")
    traj_conflict = (
        (np.sign(ds) != np.sign(dl)) & (np.abs(ds) > 1.0) & (np.abs(dl) > 0.8)
    ).astype(int)
    abrupt_thr = 20.0  # t_abrupt on synthetic marker scale
    aj = _col(frame, "abrupt_jump")
    # If the scale is not the synthetic marker units, use relative t_abrupt.
    if np.nanmax(aj) > 0 and np.nanmedian(aj[aj > 0]) < 5:
        abrupt_thr = float(np.nanquantile(aj, 0.80))  # t_abrupt = 80th pct of positives
    abrupt = (aj >= abrupt_thr).astype(int)
    disagree = _col(frame, "disagree").astype(int)

    eom = pd.DataFrame(
        {
            "u_entropy": entropy,
            "v_cross": cross_var,
            "f_traj": traj_conflict,
            "f_abrupt": abrupt,
            "f_disagree": disagree,
            "p_ref": p_ref,
        },
        index=frame.index,
    )
    eom["f_unc"] = (
        (eom["u_entropy"] >= eom["u_entropy"].quantile(0.75))
        | (eom["v_cross"] >= eom["v_cross"].quantile(0.75))
    ).astype(int)
    eom["f_disagree_models"] = (eom["v_cross"] >= eom["v_cross"].quantile(0.70)).astype(int)
    return eom


def case_losses(y: np.ndarray, p: np.ndarray, kind: str = "nll", eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    if kind == "nll":
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    if kind == "brier":
        return (p - y) ** 2
    raise ValueError(kind)


def screen_subgroups(
    eom: pd.DataFrame,
    losses: np.ndarray,
    alpha: float = 1.25,
    beta: float = 0.04,
    opportunity: np.ndarray | None = None,
    opportunity_alpha: float = 1.25,
    min_n: int = 25,
) -> List[dict]:
    """Screen by high absolute loss and/or high recoverable opportunity."""
    flags = ["f_unc", "f_traj", "f_abrupt", "f_disagree", "f_disagree_models"]
    mean_loss = float(np.mean(losses))
    mean_opp = float(np.mean(opportunity)) if opportunity is not None else None
    kept = []

    candidates: List[Tuple[str, np.ndarray]] = []
    for f in flags:
        candidates.append((f, eom[f].to_numpy() == 1))
    for i, f1 in enumerate(flags):
        for f2 in flags[i + 1 :]:
            mask = (eom[f1].to_numpy() == 1) & (eom[f2].to_numpy() == 1)
            candidates.append((f"{f1}&{f2}", mask))

    for name, mask in candidates:
        mass = float(mask.mean())
        if mass < beta or mask.sum() < min_n:
            continue
        sub_loss = float(losses[mask].mean())
        loss_hit = sub_loss >= alpha * mean_loss
        opp_hit = False
        sub_opp = None
        if opportunity is not None:
            sub_opp = float(opportunity[mask].mean())
            opp_hit = sub_opp >= opportunity_alpha * max(mean_opp, 1e-9)
        if loss_hit or opp_hit:
            kept.append(
                {
                    "name": name,
                    "mass": mass,
                    "mean_loss": sub_loss,
                    "lift": sub_loss / max(mean_loss, 1e-12),
                    "mean_opportunity": sub_opp,
                    "n": int(mask.sum()),
                    "by_loss": loss_hit,
                    "by_opportunity": opp_hit,
                }
            )
    kept.sort(
        key=lambda d: (
            -(d["mean_opportunity"] or 0.0),
            -d["lift"],
            -d["mass"],
        )
    )
    return kept


def subgroup_membership_matrix(eom: pd.DataFrame, subgroup_names: List[str]) -> np.ndarray:
    cols = []
    for name in subgroup_names:
        if "&" in name:
            f1, f2 = name.split("&")
            cols.append(((eom[f1] == 1) & (eom[f2] == 1)).astype(float).to_numpy())
        else:
            cols.append((eom[name] == 1).astype(float).to_numpy())
    if not cols:
        return np.zeros((len(eom), 0))
    return np.column_stack(cols)
