"""Strong baselines + post-hoc calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class BaselineBundle:
    models: Dict[str, object] = field(default_factory=dict)
    calibrated: Dict[str, object] = field(default_factory=dict)
    ref_name: str = "gbm"


def _make_models(seed: int = 7) -> Dict[str, object]:
    return {
        "lr": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        C=0.5,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        # Also deepen GBM so XOR/tree regions are learnable in the global fit
        "gbm": GradientBoostingClassifier(
            random_state=seed,
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=500,
                        random_state=seed,
                        early_stopping=False,
                    ),
                ),
            ]
        ),
        # Extra diversity for Oracle / routing (not always reported as primary)
        "rf": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            random_state=seed,
            n_jobs=-1,
        ),
    }


def fit_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 7,
) -> BaselineBundle:
    models = _make_models(seed)
    for name, model in models.items():
        model.fit(X_train, y_train)
    return BaselineBundle(models=models)


def predict_proba_bundle(bundle: BaselineBundle, X: np.ndarray, calibrated: bool = True) -> Dict[str, np.ndarray]:
    src = bundle.calibrated if calibrated and bundle.calibrated else bundle.models
    out = {}
    for name, model in src.items():
        if hasattr(model, "predict_proba"):
            out[name] = model.predict_proba(X)[:, 1]
        else:
            # CalibratedClassifierCV wraps estimator
            out[name] = model.predict_proba(X)[:, 1]
    return out


def with_ref_calibration(
    bundle: BaselineBundle,
    probs: Dict[str, np.ndarray],
    X: np.ndarray,
    ref_name: str,
    *,
    ref_calibrated: bool = True,
) -> Dict[str, np.ndarray]:
    """Return a copy of ``probs``; optionally use the raw ref model (no isotonic)."""
    if ref_calibrated or ref_name not in bundle.models:
        return probs
    raw = predict_proba_bundle(bundle, X, calibrated=False)
    out = dict(probs)
    out[ref_name] = raw[ref_name]
    return out


def calibrate_predictions(
    bundle: BaselineBundle,
    X_val: np.ndarray,
    y_val: np.ndarray,
    method: str = "isotonic",
) -> BaselineBundle:
    """Fit calibrators on validation only; base estimators stay frozen."""
    calibrated = {}
    for name, model in bundle.models.items():
        cal = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        cal.fit(X_val, y_val)
        calibrated[name] = cal
    bundle.calibrated = calibrated

    # Choose reference as best validation NLL among primary trio
    probs = predict_proba_bundle(bundle, X_val, calibrated=True)
    best_name, best_nll = None, np.inf
    for name in ("lr", "gbm", "mlp"):
        p = np.clip(probs[name], 1e-6, 1 - 1e-6)
        nll = -np.mean(y_val * np.log(p) + (1 - y_val) * np.log(1 - p))
        if nll < best_nll:
            best_nll, best_name = nll, name
    bundle.ref_name = best_name or "gbm"
    return bundle


def temperature_scale(logits: np.ndarray, y: np.ndarray) -> float:
    """Simple 1D temperature fit by NLL grid search on validation logits."""
    temps = np.linspace(0.5, 5.0, 46)
    best_t, best = 1.0, np.inf
    for t in temps:
        p = 1 / (1 + np.exp(-logits / t))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best:
            best, best_t = nll, float(t)
    return best_t
