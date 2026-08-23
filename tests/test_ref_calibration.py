"""Tests for ref calibration override."""

from __future__ import annotations

import numpy as np

from srr.baselines import fit_baselines, calibrate_predictions, predict_proba_bundle, with_ref_calibration


def test_with_ref_calibration_swaps_ref_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] + rng.normal(scale=0.5, size=80) > 0).astype(int)
    bundle = fit_baselines(X[:50], y[:50], seed=0)
    bundle = calibrate_predictions(bundle, X[50:65], y[50:65], method="isotonic")
    cal = predict_proba_bundle(bundle, X[65:], calibrated=True)
    raw = predict_proba_bundle(bundle, X[65:], calibrated=False)
    ref = "lr"
    mixed = with_ref_calibration(bundle, cal, X[65:], ref, ref_calibrated=False)
    assert np.allclose(mixed["gbm"], cal["gbm"])
    assert not np.allclose(mixed[ref], cal[ref])
    assert np.allclose(mixed[ref], raw[ref])
