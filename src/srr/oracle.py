"""Recoverability ladder: O3 → RIC* → RIC → SRR.

Information-theoretic recoverability (true RIC*) is not the same as
finite-sample estimable recoverability (RIC).

- O3_hindsight: argmin_m ℓ(p_m, y) — peeks at labels (diversity diagnostic).
- O_RIC_star (widehat{RIC}*): estimator / proxy for the population-optimal
  hard selector given Z, m*(z)=argmin_m E[ℓ_m|Z]. Because ref∈M, true
  L_RIC* ≤ L_ref and true Δ_pop ≥ 0. A negative empirical Δ̂_pop means the
  proxy failed dominance — not that Z is information-theoretically harmful.
  Synthetic: regress Bayes CE(p*, p_m) on Z using train∪val.
  Clinical: higher-capacity realized-loss fit on train∪val (proxy).
- O_RIC (RIC): same policy class under the router budget (val only).
- SRR: conservative conditional-regret policy (margin / uncertainty).

Population order (binary NLL/Brier):
$L_{\mathrm{O3}}\le L_{\mathrm{soft}}^\star\le L_{\mathrm{RIC}^*}\le L_{\mathrm{ref}}$.
Estimated hard proxies may violate dominance.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .eom import case_losses
from .metrics import summarize


def _router_design_matrix(probs: Dict[str, np.ndarray], eom) -> tuple[np.ndarray, List[str]]:
    names = sorted(probs)
    parts = [probs[n] for n in names]
    feat_names = [f"p_{n}" for n in names]
    for col in (
        "u_entropy",
        "v_cross",
        "f_unc",
        "f_traj",
        "f_abrupt",
        "f_disagree",
        "f_disagree_models",
    ):
        if col in eom.columns:
            parts.append(eom[col].to_numpy(dtype=float))
            feat_names.append(col)
    return np.column_stack(parts), feat_names


def expected_nll(p_true: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Bayes-expected Bernoulli NLL: E[ℓ(p,Y) | p_true] = CE(p_true, p)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pt = np.clip(p_true, 1e-6, 1 - 1e-6)
    return -(pt * np.log(p) + (1.0 - pt) * np.log(1.0 - p))


def _fit_conditional_loss_argmin(
    names: List[str],
    z_fit: np.ndarray,
    loss_targets: Dict[str, np.ndarray],
    z_te: np.ndarray,
    probs_te: Dict[str, np.ndarray],
    *,
    n_estimators: int = 100,
    max_depth: int = 2,
    seed: int = 0,
    patient_ids: np.ndarray | None = None,
    n_oof_splits: int = 5,
    use_oof_targets: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit E[loss_m|Z] and return (p_selected, pick_idx, kind_tag)."""
    kind = "in_sample_targets"
    fit_targets = loss_targets
    if use_oof_targets and patient_ids is not None:
        from .oof import crossfit_loss_targets

        fit_targets = crossfit_loss_targets(
            z_fit,
            loss_targets,
            patient_ids,
            seed=seed,
            n_splits=n_oof_splits,
            n_estimators=n_estimators,
            max_depth=max_depth,
        )
        kind = "oof_heldout_loss_targets"

    loss_hat = []
    for n in names:
        reg = GradientBoostingRegressor(
            random_state=seed,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.05,
            subsample=0.9,
        )
        reg.fit(z_fit, fit_targets[n])
        loss_hat.append(reg.predict(z_te))
    loss_hat = np.column_stack(loss_hat)
    pick = loss_hat.argmin(axis=1)
    mat = np.column_stack([probs_te[n] for n in names])
    return mat[np.arange(len(pick)), pick], pick, kind


def oracle_losses(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    ref_name: str,
    p_true: np.ndarray | None = None,
    expert_probs: Dict[str, np.ndarray] | None = None,
    eom=None,
    y_train: np.ndarray | None = None,
    probs_train: Dict[str, np.ndarray] | None = None,
    eom_train=None,
    y_star: np.ndarray | None = None,
    probs_star: Dict[str, np.ndarray] | None = None,
    eom_star=None,
    p_true_star: np.ndarray | None = None,
    p_true_train: np.ndarray | None = None,
    patient_ids_star: np.ndarray | None = None,
    patient_ids_cal: np.ndarray | None = None,
    n_oof_splits: int = 5,
    mask: np.ndarray | None = None,
    **_kwargs,
) -> dict:
    """Compute O3, RIC*, and RIC.

    Parameters
    ----------
    probs_train, eom_train, y_train
        Router-budget fitting set (typically validation) for RIC.
    probs_star, eom_star, y_star
        Larger fitting set for RIC* (typically train∪val). If omitted, RIC*
        falls back to Bayes CE regression when p_true_train/p_true_star given,
        else omitted.
    p_true
        Test-set Bayes probabilities (synthetic). Used for O1 and for
        documenting CE-based diagnostics — not for RIC*/RIC selection.
    """
    if mask is None:
        mask = np.ones(len(y), dtype=bool)

    ref = probs[ref_name]
    out = {
        "ref": summarize(y[mask], ref[mask]),
        "ref_name": ref_name,
        "n_eval": int(mask.sum()),
    }

    out["O1_perfect"] = summarize(y[mask], y[mask].astype(float))
    if p_true is not None:
        out["O1_bayes"] = summarize(y[mask], p_true[mask])

    if expert_probs:
        names_e = list(expert_probs)
        mat_e = np.column_stack([expert_probs[n] for n in names_e])
        losses_e = np.column_stack([case_losses(y, mat_e[:, j]) for j in range(mat_e.shape[1])])
        pick_e = losses_e.argmin(axis=1)
        out["O2_expert"] = summarize(y[mask], mat_e[np.arange(len(y)), pick_e][mask])

    # --- O3 hindsight ---
    names = [n for n in ("lr", "gbm", "mlp") if n in probs] or list(probs)
    mat = np.column_stack([probs[n] for n in names])
    losses = np.column_stack([case_losses(y, mat[:, j]) for j in range(mat.shape[1])])
    pick = losses.argmin(axis=1)
    p_hindsight = mat[np.arange(len(y)), pick]
    out["O3_hindsight"] = summarize(y[mask], p_hindsight[mask])
    out["O3_best"] = out["O3_hindsight"]
    out["O3_pick_freq"] = {n: float((pick[mask] == j).mean()) for j, n in enumerate(names)}
    out["O3_p"] = p_hindsight
    out["O3_pick"] = pick
    out["O3_names"] = names

    if eom is None:
        return out

    z_te, _ = _router_design_matrix({n: probs[n] for n in names}, eom)

    # --- RIC*: information-theoretic / population proxy ---
    ric_star_kind = None
    p_ric_star = None
    pick_star = None

    # Prefer train∪val (or dedicated star set) with Bayes-expected targets when available
    if (
        probs_star is not None
        and eom_star is not None
        and (p_true_star is not None or y_star is not None)
    ):
        names_s = [n for n in names if n in probs_star]
        z_star, _ = _router_design_matrix({n: probs_star[n] for n in names_s}, eom_star)
        if p_true_star is not None:
            targets = {n: expected_nll(p_true_star, probs_star[n]) for n in names_s}
            ric_star_kind = "bayes_ce_on_Z_train_union_cal"
        else:
            targets = {n: case_losses(y_star, probs_star[n]) for n in names_s}
            ric_star_kind = "oof_realized_loss_on_Z_train_union_cal"
        p_ric_star, pick_star, ric_fit_kind = _fit_conditional_loss_argmin(
            names_s,
            z_star,
            targets,
            z_te,
            {n: probs[n] for n in names_s},
            n_estimators=300 if p_true_star is None else 200,
            max_depth=3 if p_true_star is None else 2,
            seed=1,
            patient_ids=patient_ids_star,
            n_oof_splits=n_oof_splits,
            use_oof_targets=p_true_star is None,
        )
        ric_star_kind = f"{ric_star_kind}:{ric_fit_kind}"
    elif p_true is not None:
        # Infeasible diagnostic: CE(p_true, p_m) argmin uses x-level Bayes info.
        # Strictly stronger than Z-only RIC*; reported separately as RIC*_x.
        ce = np.column_stack([expected_nll(p_true, probs[n]) for n in names])
        pick_x = ce.argmin(axis=1)
        p_x = mat[np.arange(len(y)), pick_x]
        out["O_RIC_star_x"] = summarize(y[mask], p_x[mask])
        out["O_RIC_star_x_kind"] = "bayes_ce_given_x_not_Z"
        out["O_RIC_star_x_pick_freq"] = {
            n: float((pick_x[mask] == j).mean()) for j, n in enumerate(names)
        }

    if p_ric_star is not None:
        out["O_RIC_star"] = summarize(y[mask], p_ric_star[mask])
        out["O_RIC_star_p"] = p_ric_star
        out["O_RIC_star_kind"] = ric_star_kind
        out["O_RIC_star_pick_freq"] = {
            n: float((pick_star[mask] == j).mean()) for j, n in enumerate(names_s)
        }

    # --- RIC: finite-sample, router-budget (val-only) ---
    if probs_train is not None and eom_train is not None and y_train is not None:
        names_tr = [n for n in names if n in probs_train]
        z_tr, _ = _router_design_matrix({n: probs_train[n] for n in names_tr}, eom_train)
        if p_true_train is not None:
            # Still router-budget n, but Bayes targets (synthetic): isolates estimation
            # noise in Z→loss regression without label noise in targets.
            targets_tr = {n: expected_nll(p_true_train, probs_train[n]) for n in names_tr}
            ric_kind = "bayes_ce_on_Z_val_budget"
        else:
            targets_tr = {n: case_losses(y_train, probs_train[n]) for n in names_tr}
            ric_kind = "oof_realized_loss_on_Z_cal_budget"
        p_ric, pick_ric, ric_fit_kind = _fit_conditional_loss_argmin(
            names_tr,
            z_tr,
            targets_tr,
            z_te,
            {n: probs[n] for n in names_tr},
            n_estimators=100,
            max_depth=2,
            seed=0,
            patient_ids=patient_ids_cal,
            n_oof_splits=n_oof_splits,
            use_oof_targets=p_true_train is None,
        )
        ric_kind = f"{ric_kind}:{ric_fit_kind}"
        out["O_RIC"] = summarize(y[mask], p_ric[mask])
        out["O_RIC_p"] = p_ric
        out["O_RIC_kind"] = ric_kind
        out["O_RIC_pick_freq"] = {
            n: float((pick_ric[mask] == j).mean()) for j, n in enumerate(names_tr)
        }

    return out


def opportunity_decomposition(oracle_result: dict, metric: str = "nll") -> dict:
    """Four-rung recoverability decomposition.

    Population fact (ref ∈ M): true RIC* never exceeds the reference, so
    true Δ_pop = L_ref − L_RIC* ≥ 0. What we compute is usually
    \\widehat{RIC}^* (Bayes-CE regression on Z, or a clinical high-capacity
    realized-loss proxy). Then

        Δ̂_pop = L_ref − L_{\\widehat{RIC}^*}

    may be negative. A negative Δ̂_pop is *not* evidence that Z is
    information-theoretically harmful; it means the population ceiling is
    **not certified** by this estimator (proxy/estimation failure).

    Fields
    ------
    delta_pop_hat : empirical ref − \\widehat{RIC}^* (can be < 0)
    delta_pop     : certified population recoverability — equal to delta_pop_hat
                    when \\widehat{RIC}^* ≼ ref, else NaN (unidentified)
    delta_fs_hat / delta_fs : same distinction for finite-sample RIC
    ric_star_dominates_ref : L_{\\widehat{RIC}^*} ≤ L_ref
    """
    l_ref = oracle_result["ref"][metric]
    l_o3 = oracle_result["O3_hindsight"][metric]
    l_ric = oracle_result.get("O_RIC", {}).get(metric, float("nan"))
    l_star = oracle_result.get("O_RIC_star", {}).get(metric, float("nan"))
    used_x = False
    if l_star != l_star and "O_RIC_star_x" in oracle_result:
        l_star = oracle_result["O_RIC_star_x"][metric]
        used_x = True

    star_ok = l_star == l_star
    ric_ok = l_ric == l_ric
    star_dom = bool(star_ok and l_star <= l_ref + 1e-12)
    ric_dom = bool(ric_ok and l_ric <= l_ref + 1e-12)
    d_pop_hat = (l_ref - l_star) if star_ok else float("nan")
    d_fs_hat = (l_ref - l_ric) if ric_ok else float("nan")

    decomp = {
        "L_ref": l_ref,
        "L_RIC": l_ric,
        "L_RIC_star": l_star,
        "L_hindsight": l_o3,
        "L_O3": l_o3,
        "delta_hindsight": l_ref - l_o3,
        "delta_pop_hat": d_pop_hat,
        "delta_fs_hat": d_fs_hat,
        # Certified: only report a nonnegative population/fs budget when the
        # estimated selector actually beats (or ties) the reference on the
        # evaluation split. Otherwise leave unidentified (NaN).
        "delta_pop": d_pop_hat if star_dom else float("nan"),
        "delta_fs": d_fs_hat if ric_dom else float("nan"),
        "delta_est": (l_ric - l_star) if (ric_ok and star_ok) else float("nan"),
        "delta_info": (l_star - l_o3) if star_ok else float("nan"),
        "ric_star_dominates_ref": star_dom,
        "ric_dominates_ref": ric_dom,
        "population_ceiling_certified": star_dom,
        # Back-compat aliases (hat values; callers must check dominance)
        "delta_learnable": d_fs_hat,
        "delta_unlearnable": (l_ric - l_o3) if ric_ok else float("nan"),
        "RIC_star_is_x_proxy": used_x,
        "O_RIC_star_kind": oracle_result.get("O_RIC_star_kind"),
        "note": (
            "True Δ_pop = L_ref−L_RIC* ≥ 0 because ref∈M. Reported delta_pop_hat "
            "uses \\widehat{RIC}^* and may be negative (proxy failure ≠ info-theoretic "
            "harm). delta_pop is NaN unless \\widehat{RIC}^* dominates ref."
        ),
    }
    return decomp


def recoverable_gap(oracle_result: dict, metric: str = "nll") -> dict:
    """Prefer finite-sample RIC as the deployable ceiling; expose full ladder."""
    decomp = opportunity_decomposition(oracle_result, metric=metric)
    if decomp["L_RIC"] == decomp["L_RIC"]:
        return {
            "L_star": decomp["L_ref"],
            "L_O3": decomp["L_RIC"],
            "L_RIC_star": decomp["L_RIC_star"],
            "L_hindsight": decomp["L_hindsight"],
            "delta_rec": decomp["delta_fs"],
            "delta_hindsight": decomp["delta_hindsight"],
            "delta_pop": decomp["delta_pop"],
            "delta_est": decomp["delta_est"],
            "delta_info": decomp["delta_info"],
            "relative_gap": decomp["delta_fs"] / max(decomp["L_ref"], 1e-12),
            "oracle_kind": "O_RIC",
        }
    if decomp["L_RIC_star"] == decomp["L_RIC_star"]:
        return {
            "L_star": decomp["L_ref"],
            "L_O3": decomp["L_RIC_star"],
            "delta_rec": decomp["delta_pop"],
            "oracle_kind": "O_RIC_star",
        }
    return {
        "L_star": decomp["L_ref"],
        "L_O3": decomp["L_hindsight"],
        "delta_rec": decomp["delta_hindsight"],
        "oracle_kind": "O3_hindsight",
        "warning": "RIC/RIC* missing; reporting hindsight only",
    }


def gap_closed_learnable(l_ref: float, l_method: float, l_ric: float) -> float:
    """Fraction of *positive* finite-sample RIC gap closed."""
    denom = l_ref - l_ric
    if denom <= 1e-12:
        return float("nan")
    return float((l_ref - l_method) / denom)


def gap_closed_against(l_ref: float, l_method: float, l_ceiling: float) -> float:
    denom = l_ref - l_ceiling
    if denom <= 1e-12:
        return float("nan")
    return float((l_ref - l_method) / denom)


def o3_hindsight_from_probs(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    *,
    names: List[str] | None = None,
    mask: np.ndarray | None = None,
    metric: str = "nll",
) -> dict:
    """Label-peeking min-loss over a pool of probability vectors.

    Used for the standard O3 ladder and for null calibration with K perturbed
    copies of the same architecture (true diversity = 0).
    """
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    pool = names or sorted(probs)
    pool = [n for n in pool if n in probs]
    if not pool:
        raise ValueError("o3_hindsight_from_probs: empty probability pool")
    mat = np.column_stack([probs[n] for n in pool])
    losses = np.column_stack([case_losses(y, mat[:, j]) for j in range(mat.shape[1])])
    pick = losses.argmin(axis=1)
    p_hind = mat[np.arange(len(y)), pick]
    sm = summarize(y[mask], p_hind[mask])
    return {
        "names": pool,
        "metric": metric,
        "loss": float(sm[metric]),
        "pick_freq": {n: float((pick[mask] == j).mean()) for j, n in enumerate(pool)},
        "p": p_hind,
        "pick": pick,
    }


def _loss_matrix_from_probs(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    *,
    names: List[str] | None = None,
    metric: str = "nll",
) -> tuple[np.ndarray, List[str]]:
    pool = names or sorted(probs)
    pool = [n for n in pool if n in probs]
    if not pool:
        raise ValueError("_loss_matrix_from_probs: empty probability pool")
    mat = np.column_stack([probs[n] for n in pool])
    losses = np.column_stack([case_losses(y, mat[:, j]) for j in range(mat.shape[1])])
    return losses, pool


def o3_complementarity_permutation_null(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    *,
    names: List[str] | None = None,
    n_perm: int = 500,
    seed: int = 0,
    mask: np.ndarray | None = None,
) -> dict:
    """Null that preserves each model's marginal loss histogram but breaks pairing.

    For each model column, independently permute per-case losses across patients.
    Recompute label-peeking min-loss; median over ``n_perm`` draws.
    """
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    losses, pool = _loss_matrix_from_probs(y, probs, names=names)
    idx = np.where(mask)[0]
    sub = losses[idx]
    n = sub.shape[0]
    obs_pick = sub.argmin(axis=1)
    obs_loss = float(sub[np.arange(n), obs_pick].mean())

    rng = np.random.default_rng(seed)
    null_losses: list[float] = []
    for _ in range(n_perm):
        perm = sub.copy()
        for j in range(perm.shape[1]):
            perm[:, j] = rng.permutation(perm[:, j])
        pick = perm.argmin(axis=1)
        null_losses.append(float(perm[np.arange(n), pick].mean()))
    null_arr = np.asarray(null_losses, dtype=float)
    return {
        "names": pool,
        "loss_obs": obs_loss,
        "loss_null_median": float(np.median(null_arr)),
        "loss_null_q25": float(np.quantile(null_arr, 0.25)),
        "loss_null_q75": float(np.quantile(null_arr, 0.75)),
        "n_perm": int(n_perm),
    }


def finite_partition_hard_oracle(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    z: np.ndarray,
    *,
    names: List[str] | None = None,
    n_cells: int = 8,
    fit_mask: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
) -> dict:
    """Cell-restricted hard argmin (finite-partition plug-in; Prop.~7/8 style).

    Partition ``z`` into ``n_cells`` quantile bins fit on ``fit_mask``, estimate
    per-cell mean loss per model on the fit sample, apply cell-wise argmin on
    ``eval_mask``.
    """
    if fit_mask is None:
        fit_mask = np.ones(len(y), dtype=bool)
    if eval_mask is None:
        eval_mask = np.ones(len(y), dtype=bool)
    losses, pool = _loss_matrix_from_probs(y, probs, names=names)
    z = np.asarray(z, dtype=float).ravel()
    z_fit = z[fit_mask]
    edges = np.quantile(z_fit, np.linspace(0.0, 1.0, n_cells + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([z_fit.min() - 1e-9, z_fit.max() + 1e-9])
    cells = np.clip(np.digitize(z, edges[1:-1], right=False), 0, len(edges) - 2)
    n_c = int(cells.max()) + 1
    policy = np.zeros(n_c, dtype=int)
    for c in range(n_c):
        idx = np.where((cells == c) & fit_mask)[0]
        if len(idx) == 0:
            policy[c] = 0
            continue
        policy[c] = int(losses[idx].mean(axis=0).argmin())
    eval_idx = np.where(eval_mask)[0]
    picks = policy[cells[eval_idx]]
    mat = np.column_stack([probs[n] for n in pool])
    p_sel = mat[eval_idx, picks]
    sm = summarize(y[eval_idx], p_sel)
    return {
        "names": pool,
        "n_cells": n_c,
        "loss": float(sm["nll"]),
        "brier": float(sm["brier"]),
        "pick_freq": {pool[j]: float((picks == j).mean()) for j in range(len(pool))},
        "z_feature": "quantile_partition",
    }
