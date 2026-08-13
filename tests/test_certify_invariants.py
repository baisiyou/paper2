"""Unit tests for certification invariants (theory + implementation)."""

from __future__ import annotations

import math

import numpy as np

# pytest is optional; keep this file runnable as a script.
try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

from srr.certify import (
    apply_certification,
    certify_from_differences,
    difference_loss_bound,
    hoeffding_radius,
    hoeffding_ucb,
)


def test_hoeffding_radius_is_double_old_bug():
    B = difference_loss_bound()
    n, alpha = 500, 0.05
    R = 2 * B
    canon = R * math.sqrt(math.log(1 / alpha) / (2 * n))
    code = hoeffding_radius(n, alpha, B)
    old = B * math.sqrt(math.log(1 / alpha) / (2 * n))
    assert abs(code - canon) < 1e-12
    assert abs(code / old - 2.0) < 1e-12


def test_certified_iff_U_negative_and_B_matches():
    rng = np.random.default_rng(1)
    B = 1.0
    for method in ("bootstrap", "hoeffding", "bernstein", "combined"):
        d = np.clip(rng.normal(-0.02, 0.05, size=120), -B, B)
        cert = certify_from_differences(
            d, alpha=0.05, n_boot=300, seed=2, method=method, bound=B
        )
        assert cert.certified == (cert.U < 0)
        assert abs(cert.B_cert - max(0.0, -cert.U)) < 1e-12
        out = apply_certification(cert, np.full(120, 0.4), np.full(120, 0.4))
        assert out["certified"] == cert.certified
        if not cert.certified:
            assert out["B_cert"] == 0.0


def test_gamma_margin_requires_U_below_minus_gamma():
    # Construct differences with clearly negative mean so Boot U << 0.
    d = np.full(200, -0.02)
    cert0 = certify_from_differences(
        d, alpha=0.05, n_boot=200, seed=3, method="bootstrap", bound=1.0, margin_gamma=0.0
    )
    assert cert0.certified and cert0.U < 0
    cert_g = certify_from_differences(
        d, alpha=0.05, n_boot=200, seed=3, method="bootstrap", bound=1.0, margin_gamma=0.05
    )
    # U ≈ -0.02 > -0.05 ⇒ fail under γ=0.05
    assert cert_g.U > -0.05
    assert not cert_g.certified
    assert cert_g.B_cert == 0.0


def test_hoeffding_ucb_never_certifies_exact_zero_mean_with_large_B():
    d = np.zeros(500)
    B = difference_loss_bound()  # ~13.8
    cert = certify_from_differences(d, method="hoeffding", bound=B, alpha=0.05)
    assert cert.mean_D == 0.0
    assert cert.U == hoeffding_ucb(0.0, 500, 0.05, B)
    assert cert.U > 0
    assert not cert.certified
    assert cert.B_cert == 0.0
