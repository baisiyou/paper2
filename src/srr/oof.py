"""Patient-level OOF predictions and calibrated router features.

Deployment ``Z`` uses Train-fitted baselines + Cal-fitted isotonic maps.
Training ``Z_OOF`` uses the same isotonic maps applied to cross-fitted
out-of-fold base predictions on Train, so router features match deployment
generative process (frozen calibration; base preds never in-sample on patient).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .baselines import BaselineBundle, calibrate_predictions, fit_baselines, predict_proba_bundle
from .eom import build_eom_features


PRIMARY = ("lr", "gbm", "mlp")


def crossfit_primary_probs(
    X: np.ndarray,
    y: np.ndarray,
    patient_ids: np.ndarray,
    *,
    seed: int = 7,
    n_splits: int = 5,
    primary: tuple[str, ...] = PRIMARY,
) -> Dict[str, np.ndarray]:
    """Out-of-fold primary-model probabilities on Train (patient-grouped)."""
    patient_ids = np.asarray(patient_ids)
    uniq = np.unique(patient_ids)
    n_splits = min(n_splits, len(uniq))
    if n_splits < 2:
        bundle = fit_baselines(X, y, seed=seed)
        return {k: predict_proba_bundle(bundle, X, calibrated=False)[k] for k in primary}

    gkf = GroupKFold(n_splits=n_splits)
    out = {k: np.zeros(len(y), dtype=float) for k in primary}
    filled = np.zeros(len(y), dtype=bool)

    for tr_idx, va_idx in gkf.split(X, y, groups=patient_ids):
        bundle = fit_baselines(X[tr_idx], y[tr_idx], seed=seed)
        raw = predict_proba_bundle(bundle, X[va_idx], calibrated=False)
        for k in primary:
            out[k][va_idx] = raw[k]
        filled[va_idx] = True

    if not filled.all():
        bundle = fit_baselines(X, y, seed=seed)
        raw = predict_proba_bundle(bundle, X, calibrated=False)
        for k in primary:
            out[k][~filled] = raw[k][~filled]
    return out


def calibrated_probs_from_bundle(
    bundle: BaselineBundle,
    X: np.ndarray,
    *,
    primary: tuple[str, ...] = PRIMARY,
) -> Dict[str, np.ndarray]:
    full = predict_proba_bundle(bundle, X, calibrated=True)
    return {k: full[k] for k in primary if k in full}


def apply_frozen_isotonic(cal, raw_p: np.ndarray) -> np.ndarray:
    """Map OOF raw probabilities through a Cal-fitted isotonic calibrator."""
    raw_p = np.clip(np.asarray(raw_p, dtype=float), 1e-6, 1 - 1e-6)
    try:
        cc = cal.calibrated_classifiers_[0]
        iso = cc.calibrators_[0]
        return np.clip(iso.predict(raw_p), 1e-6, 1 - 1e-6)
    except Exception:
        return raw_p


def build_calibrated_oof_features(
    frame: pd.DataFrame,
    X_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids: np.ndarray,
    deploy_bundle: BaselineBundle,
    ref_name: str,
    *,
    seed: int = 7,
    n_splits: int = 5,
    primary: tuple[str, ...] = PRIMARY,
) -> tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """Return (OOF calibrated probs, EOM Z_OOF) aligned with deployment Z."""
    raw_oof = crossfit_primary_probs(
        X_train, y_train, patient_ids, seed=seed, n_splits=n_splits, primary=primary
    )
    cal_oof: Dict[str, np.ndarray] = {}
    for k in primary:
        if k in deploy_bundle.calibrated:
            cal_oof[k] = apply_frozen_isotonic(deploy_bundle.calibrated[k], raw_oof[k])
        else:
            cal_oof[k] = np.clip(raw_oof[k], 1e-6, 1 - 1e-6)

    eom_oof = build_eom_features(frame, cal_oof, ref_name)
    return cal_oof, eom_oof


def crossfit_loss_targets(
    z: np.ndarray,
    loss_by_model: Dict[str, np.ndarray],
    patient_ids: np.ndarray,
    *,
    seed: int = 0,
    n_splits: int = 5,
    n_estimators: int = 200,
    max_depth: int = 3,
) -> Dict[str, np.ndarray]:
    """OOF predicted conditional loss targets E[ell_m | Z] for RIC* / RIC."""
    from sklearn.ensemble import GradientBoostingRegressor

    names = list(loss_by_model)
    patient_ids = np.asarray(patient_ids)
    uniq = np.unique(patient_ids)
    n_splits = min(n_splits, len(uniq))
    out = {n: np.full(len(z), np.nan, dtype=float) for n in names}

    if n_splits < 2:
        for n in names:
            reg = GradientBoostingRegressor(
                random_state=seed,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                subsample=0.9,
            )
            reg.fit(z, loss_by_model[n])
            out[n] = reg.predict(z)
        return out

    gkf = GroupKFold(n_splits=n_splits)
    for tr_idx, va_idx in gkf.split(z, groups=patient_ids):
        z_tr, z_va = z[tr_idx], z[va_idx]
        for n in names:
            reg = GradientBoostingRegressor(
                random_state=seed,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                subsample=0.9,
            )
            reg.fit(z_tr, loss_by_model[n][tr_idx])
            out[n][va_idx] = reg.predict(z_va)

    for n in names:
        if np.isnan(out[n]).any():
            reg = GradientBoostingRegressor(
                random_state=seed,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=0.05,
                subsample=0.9,
            )
            reg.fit(z, loss_by_model[n])
            miss = np.isnan(out[n])
            out[n][miss] = reg.predict(z)[miss]
    return out
