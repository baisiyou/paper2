"""Selective Recovery via conditional regret estimation.

Instead of predicting the noisy per-case winner
  s* = argmin_m ℓ(p_m, y),
we estimate conditional regret relative to a reference:
  d_m(z) = E[ℓ_m − ℓ_ref | Z=z].
Switch to m only if d̂_m(z) < −δ_sw and a confidence bound still supports gain.
δ_sw is the router switch margin (config: router.switch_delta); never confuse
with the CRR deploy margin γ (certify.margin_gamma).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .eom import case_losses, subgroup_membership_matrix


@dataclass
class Router:
    ref_name: str
    class_names: List[str]
    feature_names: List[str]
    regret_models: Dict[str, object] = field(default_factory=dict)
    residual_std: Dict[str, float] = field(default_factory=dict)
    switch_delta: float = 0.02  # δ_sw: switch iff d̂ < -δ_sw
    z_score: float = 1.0  # ~84% one-sided; set 0 to disable CB
    max_entropy_q: float = 0.90  # do not switch when entropy above this val quantile
    entropy_threshold: float | None = None
    # legacy fields kept so old apply paths / summaries don't break
    subgroup_names: List[str] = field(default_factory=list)
    specialist: Dict[str, str] = field(default_factory=dict)
    gate_model: object | None = None
    global_alt: str | None = None
    kind: str = "conditional_regret"

    @property
    def delta(self) -> float:
        """Alias for switch_delta (legacy name)."""
        return self.switch_delta

    @delta.setter
    def delta(self, value: float) -> None:
        self.switch_delta = float(value)


def _design(probs: Dict[str, np.ndarray], eom, names: List[str], subgroup_names: List[str] | None = None):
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
        parts.append(eom[col].to_numpy(dtype=float))
        feat_names.append(col)
    X = np.column_stack(parts)
    if subgroup_names:
        mem = subgroup_membership_matrix(eom, subgroup_names)
        if mem.size:
            X = np.column_stack([X, mem])
            feat_names = feat_names + [f"sub_{s}" for s in subgroup_names]
    return X, feat_names


def fit_router(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    eom,
    ref_name: str,
    subgroup_names: List[str] | None = None,
    switch_delta: float | None = None,
    delta: float | None = None,  # legacy alias for switch_delta
    seed: int = 7,
    model_type: str = "gbm",
    primary_only: bool = True,
    min_n: int = 30,
    require_global_nonworse: bool = True,
    global_slack: float = 0.01,
    min_gate_n: int = 80,
    z_score: float = 1.0,
    max_entropy_q: float = 0.90,
    entropy_threshold: float | None = None,
    patient_ids: np.ndarray | None = None,
    n_oof_splits: int = 5,
    probs_fit: Dict[str, np.ndarray] | None = None,
    eom_fit=None,
    **_kwargs,
) -> Router:
    """Fit conditional-regret regressors d_m(Z) for each non-reference model.

    When ``probs_fit`` / ``eom_fit`` are supplied (calibrated OOF on Train),
    router training uses Z_OOF with OOF loss targets; deployment still uses
    full-fit calibrated Z via ``apply_router(probs, eom, ...)``.

    Residual scales use patient-level OOF cross-fitting. ``entropy_threshold``
    must be set from Cal quantiles — never from Train/Cert/Test.
    """
    if switch_delta is None:
        switch_delta = 0.02 if delta is None else float(delta)
    else:
        switch_delta = float(switch_delta)
    names = [n for n in ("lr", "gbm", "mlp") if n in probs]
    if ref_name not in names:
        ref_name = names[0]
    subgroup_names = subgroup_names or []

    probs_tr = probs_fit if probs_fit is not None else probs
    eom_tr = eom_fit if eom_fit is not None else eom

    X, feat_names = _design(probs_tr, eom_tr, names, subgroup_names)
    ref_loss = case_losses(y, probs_tr[ref_name])
    if entropy_threshold is None:
        entropy_threshold = float(np.quantile(eom["u_entropy"].to_numpy(), max_entropy_q))

    regret_models: Dict[str, object] = {}
    residual_std: Dict[str, float] = {}
    global_alt, global_alt_nll = None, np.inf
    ref_nll = float(ref_loss.mean())

    alt_names = [n for n in names if n != ref_name]
    oof_resid: Dict[str, np.ndarray] = {n: np.zeros(len(y), dtype=float) for n in alt_names}
    use_oof = False
    if patient_ids is not None and len(alt_names) > 0:
        patient_ids = np.asarray(patient_ids)
        uniq = np.unique(patient_ids)
        n_splits = min(n_oof_splits, len(uniq))
        if n_splits >= 2:
            from sklearn.model_selection import GroupKFold

            gkf = GroupKFold(n_splits=n_splits)
            use_oof = True
            for tr_idx, va_idx in gkf.split(X, y, groups=patient_ids):
                X_tr, X_va = X[tr_idx], X[va_idx]
                y_tr, y_va = y[tr_idx], y[va_idx]
                ref_va = case_losses(y_va, probs_tr[ref_name][va_idx])
                for n in alt_names:
                    d_va = case_losses(y_va, probs_tr[n][va_idx]) - ref_va
                    reg = GradientBoostingRegressor(
                        random_state=seed,
                        n_estimators=120,
                        max_depth=2,
                        learning_rate=0.05,
                        subsample=0.9,
                    )
                    d_tr = case_losses(y_tr, probs_tr[n][tr_idx]) - case_losses(
                        y_tr, probs_tr[ref_name][tr_idx]
                    )
                    reg.fit(X_tr, d_tr)
                    oof_resid[n][va_idx] = d_va - reg.predict(X_va)

    for n in names:
        nll = float(case_losses(y, probs_tr[n]).mean())
        if n != ref_name and nll < global_alt_nll:
            global_alt_nll, global_alt = nll, n
        if n == ref_name:
            continue
        d = case_losses(y, probs_tr[n]) - ref_loss
        reg = GradientBoostingRegressor(
            random_state=seed,
            n_estimators=120,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
        )
        reg.fit(X, d)
        pred = reg.predict(X)
        if use_oof and np.any(oof_resid[n] != 0):
            resid = oof_resid[n]
            # folds with no OOF assignment stay 0; fall back to in-sample for those
            missing = resid == 0
            if missing.any():
                resid = resid.copy()
                resid[missing] = (d - pred)[missing]
        else:
            resid = d - pred
        regret_models[n] = reg
        residual_std[n] = float(max(np.std(resid), 1e-4))

    if global_alt is not None and global_alt_nll >= ref_nll:
        global_alt = None

    specialist: Dict[str, str] = {}
    for sname in subgroup_names:
        if "&" in sname:
            f1, f2 = sname.split("&")
            mask = (eom[f1].to_numpy() == 1) & (eom[f2].to_numpy() == 1)
        else:
            mask = eom[sname].to_numpy() == 1
        if mask.sum() < min_n:
            continue
        best, best_nll = ref_name, float(ref_loss[mask].mean())
        for n in names:
            nll = float(case_losses(y, probs_tr[n])[mask].mean())
            if nll < best_nll:
                best, best_nll = n, nll
        if best != ref_name and float(ref_loss[mask].mean()) - best_nll >= switch_delta:
            if require_global_nonworse:
                if float(case_losses(y, probs_tr[best]).mean()) > ref_nll + global_slack:
                    continue
            specialist[sname] = best

    kind = "conditional_regret_oof_calibrated" if (probs_fit is not None or use_oof) else "conditional_regret"
    return Router(
        ref_name=ref_name,
        class_names=names,
        feature_names=feat_names,
        regret_models=regret_models,
        residual_std=residual_std,
        switch_delta=switch_delta,
        z_score=z_score,
        max_entropy_q=max_entropy_q,
        entropy_threshold=entropy_threshold,
        subgroup_names=subgroup_names,
        specialist=specialist,
        global_alt=global_alt,
        kind=kind,
    )


def apply_router(
    router: Router,
    probs: Dict[str, np.ndarray],
    eom,
    subgroup_names: List[str] | None = None,
) -> dict:
    """Emit ref unless some model has confident negative conditional regret."""
    names = router.class_names
    ref = probs[router.ref_name]
    out = ref.copy()
    switched = np.zeros(len(ref), dtype=bool)
    chosen = np.array([router.ref_name] * len(ref), dtype=object)
    estimated_gain = np.zeros(len(ref), dtype=float)

    if not router.regret_models:
        return {
            "p": out,
            "switched": switched,
            "chosen": chosen,
            "switch_rate": 0.0,
            "estimated_gain": estimated_gain,
        }

    X, _ = _design(probs, eom, names, subgroup_names or router.subgroup_names)
    # d_hat[m, i]
    d_hat = {}
    d_ucb = {}  # upper confidence bound on regret (less negative = worse)
    for m, model in router.regret_models.items():
        pred = model.predict(X)
        d_hat[m] = pred
        d_ucb[m] = pred + router.z_score * router.residual_std.get(m, 0.0)

    entropy = eom["u_entropy"].to_numpy()
    thr = router.entropy_threshold
    if thr is None:
        raise ValueError(
            "entropy_threshold must be set from Cal before apply_router; "
            "do not re-estimate gates on Cert/Test."
        )
    low_unc = entropy <= thr

    for i in range(len(ref)):
        if not low_unc[i]:
            continue
        best_m, best_d = None, 0.0
        for m, pred in d_hat.items():
            # Require estimated gain and confidence bound
            if pred[i] < -router.switch_delta and d_ucb[m][i] < -0.5 * router.switch_delta:
                if best_m is None or pred[i] < best_d:
                    best_m, best_d = m, float(pred[i])
        if best_m is not None:
            out[i] = probs[best_m][i]
            switched[i] = True
            chosen[i] = best_m
            estimated_gain[i] = -best_d

    return {
        "p": out,
        "switched": switched,
        "chosen": chosen,
        "switch_rate": float(switched.mean()),
        "estimated_gain": estimated_gain,
        "entropy_threshold": thr,
    }


def uncertainty_gate_switch(
    y: np.ndarray,
    probs: Dict[str, np.ndarray],
    eom,
    ref_name: str,
    quantile: float = 0.7,
) -> dict:
    ref = probs[ref_name]
    high_u = eom["u_entropy"].to_numpy() >= np.quantile(eom["u_entropy"], quantile)
    names = [n for n in probs if n != ref_name]
    if not names:
        return {"p": ref.copy(), "switched": high_u, "switch_rate": float(high_u.mean())}
    alt = np.mean(np.column_stack([probs[n] for n in names]), axis=1)
    out = ref.copy()
    out[high_u] = alt[high_u]
    return {"p": out, "switched": high_u, "switch_rate": float(high_u.mean())}


def random_switch(
    probs: Dict[str, np.ndarray],
    ref_name: str,
    switch_rate: float,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    ref = probs[ref_name]
    names = [n for n in probs if n != ref_name]
    out = ref.copy()
    switched = rng.random(len(ref)) < switch_rate
    for i in np.where(switched)[0]:
        n = names[int(rng.integers(0, len(names)))]
        out[i] = probs[n][i]
    return {"p": out, "switched": switched, "switch_rate": float(switched.mean())}
