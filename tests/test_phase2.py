"""Tests for decision-curve utilities and Formal NI."""

from __future__ import annotations

import numpy as np

from srr.certify import formal_eb_noninferiority, formal_noninferiority, formal_superiority
from srr.decision_curve import gamma_margin_sweep, max_net_benefit_gain, net_benefit, net_benefit_curve
from srr.oracle import finite_partition_hard_oracle, o3_complementarity_permutation_null


def test_net_benefit_treat_all_dominates_high_threshold():
    y = np.array([1, 1, 0, 0], dtype=float)
    p = np.array([0.9, 0.8, 0.2, 0.1])
    assert net_benefit(y, p, 0.10) > net_benefit(y, np.zeros_like(p), 0.10)


def test_gamma_margin_sweep_monotone_pass():
    rows = gamma_margin_sweep(-0.005, -0.02, np.array([0.0, 0.005, 0.01, 0.02]))
    assert rows[0]["passes"]
    assert not rows[-1]["passes"]


def test_formal_ni_passes_when_mean_negative_large_n():
    rng = np.random.default_rng(0)
    d = np.clip(rng.normal(-0.05, 0.02, size=500), -1, 1)
    out = formal_noninferiority(d, gamma_harm=0.10, bound=1.0)
    assert out["passes"]


def test_formal_eb_ni_tighter_than_hoeffding_on_brier():
    rng = np.random.default_rng(1)
    d = np.clip(rng.normal(-0.03, 0.04, size=327), -1, 1)
    h = formal_noninferiority(d, gamma_harm=0.10, bound=1.0)
    e = formal_eb_noninferiority(d, gamma_harm=0.10, bound=1.0)
    assert e["U"] <= h["U"] + 1e-9


def test_max_net_benefit_gain_detects_advantage():
    y = np.array([1, 1, 0, 0, 0], dtype=float)
    p_ref = np.array([0.55, 0.55, 0.45, 0.45, 0.45])
    p_alt = np.array([0.90, 0.90, 0.10, 0.10, 0.10])
    out = max_net_benefit_gain(y, p_alt, p_ref)
    assert out["max_delta_nb"] > 0.0


def test_formal_superiority_requires_negative_ucb():
    d = np.full(500, -0.15)
    out = formal_superiority(d, gamma=0.01, bound=1.0, gate="hoeffding")
    assert out["passes"]


def test_finite_partition_oracle_picks_better_expert_in_cells():
    y = np.array([0, 0, 1, 1], dtype=float)
    probs = {
        "a": np.array([0.1, 0.1, 0.9, 0.9]),
        "b": np.array([0.9, 0.9, 0.1, 0.1]),
    }
    z = np.array([0.1, 0.2, 0.8, 0.9])
    fit = np.array([True, True, True, False])
    eval_ = np.array([False, False, False, True])
    out = finite_partition_hard_oracle(
        y,
        probs,
        z,
        n_cells=2,
        fit_mask=fit,
        eval_mask=eval_,
    )
    assert out["loss"] < 0.5
