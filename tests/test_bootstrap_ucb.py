"""Tests for bootstrap UCB variants."""

from __future__ import annotations

import numpy as np

from srr.bootstrap_ucb import BOOT_VARIANTS, bootstrap_ucb, bootstrap_ucb_all_variants


def test_all_variants_return_finite_U_on_gaussian():
    rng = np.random.default_rng(0)
    d = np.clip(rng.normal(-0.02, 0.05, size=80), -1, 1)
    out = bootstrap_ucb_all_variants(d, alpha=0.05, n_boot=300, seed=1, margin_gamma=0.0)
    assert set(out) == set(BOOT_VARIANTS)
    for variant, info in out.items():
        assert info["U"] == info["U"]
        assert isinstance(info["passes"], bool)


def test_percentile_matches_negative_mean_pass():
    d = np.full(120, -0.03)
    U, _ = bootstrap_ucb(d, alpha=0.05, n_boot=200, seed=2, variant="percentile")
    assert U < 0
    allv = bootstrap_ucb_all_variants(d, n_boot=200, seed=2, margin_gamma=0.0)
    assert allv["percentile"]["passes"]


def test_studentized_not_wilder_than_percentile_on_iid():
    rng = np.random.default_rng(3)
    d = np.clip(rng.normal(-0.015, 0.04, size=200), -1, 1)
    U_p, _ = bootstrap_ucb(d, n_boot=400, seed=4, variant="percentile")
    U_s, _ = bootstrap_ucb(d, n_boot=400, seed=4, variant="studentized")
    assert abs(U_p - U_s) < 0.05
