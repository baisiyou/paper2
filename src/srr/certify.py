"""Recoverability certification for selective routing.

Gates (run separately for debugging):
  - bootstrap: patient-block bootstrap one-sided UCB
  - hoeffding: bounded-loss Hoeffding UCB (finite-sample risk control)
  - bernstein: Maurer–Pontil Thm.~4 empirical-Bernstein UCB (scaled to range R)
  - combined: U = max(U_boot, U_hoeff, U_bern)

Hoeffding (corrected). For i.i.d. d_i ∈ [a, b] with range R = b − a,
  P(μ̂ − μ ≥ t) ≤ exp(−2 n t² / R²).
One-sided UCB at level α uses t = R √(log(1/α) / (2n)).
For |d_i| ≤ B we have a = −B, b = B, R = 2B, hence
  U = μ̂ + 2B √(log(1/α)/(2n)) = μ̂ + B √(2 log(1/α)/n).
(The previous radius used B √(log(1/α)/(2n)), which is half the correct width.)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .eom import case_losses


@dataclass
class CertificationResult:
    certified: bool
    mean_D: float
    U: float
    B_cert: float
    alpha: float
    n_boot: int
    n: int
    ci_twosided: tuple[float, float] | None = None
    method: str = "bootstrap_ucb"
    loss_bound: float | None = None
    U_components: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    gate_name: str = ""  # "CRR-Boot" | "CRR-Formal"
    note: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        if d.get("ci_twosided") is not None:
            d["ci_twosided"] = list(d["ci_twosided"])
        return d


def difference_diagnostics(
    d: np.ndarray,
    *,
    eps: float = 1e-6,
    eps_grid: tuple[float, ...] = (1e-8, 1e-6, 1e-4, 1e-2),
) -> dict:
    """Tail / clipping diagnostics for casewise d_i = ℓ_π − ℓ_ref."""
    d = np.asarray(d, dtype=float)
    B = difference_loss_bound(eps)
    if len(d) == 0:
        return {"n": 0, "B_clip": B, "eps": eps}
    qs = [0.01, 0.05, 0.5, 0.95, 0.99]
    qvals = np.quantile(d, qs)
    abs_d = np.abs(d)
    return {
        "n": int(len(d)),
        "eps": eps,
        "B_clip": B,
        "mean": float(np.mean(d)),
        "std": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
        "min": float(np.min(d)),
        "max": float(np.max(d)),
        "max_abs": float(np.max(abs_d)),
        "quantiles": {f"q{int(100*q):02d}": float(v) for q, v in zip(qs, qvals)},
        "frac_near_clip_bound": float(np.mean(abs_d >= 0.9 * B)),
        "frac_abs_gt_1": float(np.mean(abs_d > 1.0)),
        "frac_abs_gt_2": float(np.mean(abs_d > 2.0)),
        "hoeffding_radius": float(hoeffding_radius(len(d), 0.05, B)),
        "note_wide_ucb": (
            "Hoeffding radius uses worst-case B=−log(ε)≈13.8 for clipped NLL; "
            "clinical Cert n is often small ⇒ U_Formal is very wide even if mean_D<0."
        ),
    }


def clipping_sensitivity(
    y: np.ndarray,
    p_candidate: np.ndarray,
    p_ref: np.ndarray,
    *,
    patient_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 7,
    eps_grid: tuple[float, ...] = (1e-8, 1e-6, 1e-4, 1e-2),
) -> list[dict]:
    """ε-clipping sensitivity of the *gates*, not only mean_D.

    For each ε we recompute casewise d_i under clipped NLL and report:
      - mean_D, max|d|
      - U_Boot / B_Boot  (percentile bootstrap UCB; empirical)
      - U_Formal / B_Formal (Hoeffding UCB; finite-sample under |d|≤−log ε)
    This is the quantity readers need: does the Boot deploy decision flip with ε?
    """
    rows = []
    for eps in eps_grid:
        boot = certify_recovery(
            y,
            p_candidate,
            p_ref,
            patient_ids=patient_ids,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed,
            method="bootstrap",
            eps=eps,
        )
        formal = certify_recovery(
            y,
            p_candidate,
            p_ref,
            patient_ids=patient_ids,
            alpha=alpha,
            n_boot=0,
            seed=seed,
            method="hoeffding",
            eps=eps,
        )
        rows.append(
            {
                "eps": eps,
                "B_clip": float(difference_loss_bound(eps)),
                "mean_D": boot.mean_D,
                "max_abs_d": float((boot.diagnostics or {}).get("max_abs", float("nan"))),
                "std_D": float((boot.diagnostics or {}).get("std", float("nan"))),
                "U_boot": boot.U,
                "B_boot": boot.B_cert,
                "boot_certified": boot.certified,
                "U_formal": formal.U,
                "B_formal": formal.B_cert,
                "formal_certified": formal.certified,
                "hoeffding_radius": float(hoeffding_radius(boot.n, alpha, difference_loss_bound(eps))),
            }
        )
    return rows


def per_case_nll_bound(eps: float = 1e-6) -> float:
    """Upper bound on clipped Bernoulli NLL: −log(ε)."""
    return float(-math.log(eps))


def difference_loss_bound(eps: float = 1e-6) -> float:
    """Bound B s.t. d_i = ℓ_π − ℓ_ref ∈ [−B, B] under clipped NLL.

    Both losses are in [0, −log(ε)], so |d_i| ≤ −log(ε).
    """
    return per_case_nll_bound(eps)


def difference_brier_bound() -> float:
    """Bound B=1 for Brier differences: (p−y)² ∈ [0,1] ⇒ d ∈ [−1,1]."""
    return 1.0


def hoeffding_radius(n: int, alpha: float, bound: float) -> float:
    """Correct one-sided Hoeffding radius for d_i ∈ [−bound, bound] (range 2·bound)."""
    if n <= 0:
        return float("nan")
    # R = 2B; t = R * sqrt(log(1/α)/(2n)) = B * sqrt(2 log(1/α)/n)
    return float(bound * math.sqrt(2.0 * math.log(1.0 / alpha) / n))


def hoeffding_ucb(mean_D: float, n: int, alpha: float, bound: float) -> float:
    """One-sided Hoeffding UCB: μ̂ + B√(2 log(1/α)/n) for |d_i|≤B."""
    return float(mean_D + hoeffding_radius(n, alpha, bound))


def bernstein_ucb(d: np.ndarray, alpha: float, bound: float) -> float:
    """Maurer–Pontil (2009) Thm.~4 empirical-Bernstein UCB, scaled to range R.

    For Z_i ∈ [0,1], Thm.~4 gives (with sample variance V_n, level δ):
      E[Z] − Z̄ ≤ √(2 V_n ln(2/δ)/n) + 7 ln(2/δ)/(3(n−1)).
    For d_i ∈ [−bound, bound] (R = 2·bound), apply the affine map
    Z = (d+bound)/R and translate back: with δ = α,
      U = μ̂ + √(2 v̂ ln(2/α)/n) + 7 R ln(2/α)/(3(n−1)),
    where v̂ is the unbiased sample variance of the d_i.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n <= 1:
        return float(np.mean(d) + 2.0 * bound)
    mu = float(np.mean(d))
    v = float(np.var(d, ddof=1))
    log2a = math.log(2.0 / alpha)
    R = 2.0 * bound
    rad = math.sqrt(2.0 * v * log2a / n) + (7.0 * R * log2a) / (3.0 * (n - 1))
    return mu + rad


def certify_from_differences(
    d: np.ndarray,
    *,
    patient_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 7,
    method: str = "bootstrap",
    bound: float | None = None,
    eps: float = 1e-6,
    margin_gamma: float = 0.0,
) -> CertificationResult:
    """Certify E[D]<0 from casewise differences d_i (shared by all gates)."""
    d = np.asarray(d, dtype=float)
    n = int(len(d))
    B = float(difference_loss_bound(eps) if bound is None else bound)
    if n == 0:
        return CertificationResult(
            certified=False,
            mean_D=float("nan"),
            U=float("nan"),
            B_cert=0.0,
            alpha=alpha,
            n_boot=0,
            n=0,
            method=method,
            loss_bound=B,
            note="empty evaluation set",
        )

    mean_D = float(np.mean(d))
    U_h = hoeffding_ucb(mean_D, n, alpha, B)
    U_z = bernstein_ucb(d, alpha, B)
    U_b = float("nan")
    boot_ci = None

    if method in ("bootstrap", "combined"):
        rng = np.random.default_rng(seed)
        if patient_ids is None:
            unique = np.arange(n)
            block_index = None
        else:
            patient_ids = np.asarray(patient_ids)
            unique = np.unique(patient_ids)
            block_index = {pid: np.where(patient_ids == pid)[0] for pid in unique}

        boots = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            sampled = rng.choice(unique, size=len(unique), replace=True)
            if block_index is None:
                idx = sampled
            else:
                idx = np.concatenate([block_index[pid] for pid in sampled])
            boots[b] = float(np.mean(d[idx]))
        U_b = float(np.quantile(boots, 1.0 - alpha))
        lo, hi = np.quantile(boots, [alpha / 2.0, 1.0 - alpha / 2.0])
        boot_ci = (float(lo), float(hi))

    components = {"hoeffding": U_h, "bernstein": U_z, "bootstrap": U_b}

    if method == "bootstrap":
        U, chosen, gate_name = U_b, "patient_block_bootstrap_ucb", "CRR-Boot"
    elif method == "hoeffding":
        U, chosen, gate_name = U_h, "hoeffding_ucb", "CRR-Formal"
    elif method == "bernstein":
        U, chosen, gate_name = U_z, "empirical_bernstein_ucb", "CRR-Formal-EB"
    elif method == "combined":
        parts = [u for u in (U_b, U_h, U_z) if u == u]
        U = float(max(parts)) if parts else float("nan")
        chosen, gate_name = "combined_max_boot_hoeff_bern", "CRR-Combined"
    else:
        raise ValueError(f"Unknown certification method: {method}")

    B_cert = float(max(0.0, -U - margin_gamma)) if U == U else 0.0
    # Empirical Boot / Formal: pass iff U < −γ (γ=0 recovers classical H0: μ≥0).
    # Interpreting γ>0 as testing H0: μ ≥ −γ (minimum practical NLL gain).
    passes = bool(U < -margin_gamma) if U == U else False
    diag = difference_diagnostics(d, eps=eps)
    return CertificationResult(
        certified=passes,
        mean_D=mean_D,
        U=float(U),
        B_cert=B_cert,
        alpha=alpha,
        n_boot=n_boot if method in ("bootstrap", "combined") else 0,
        n=n,
        ci_twosided=boot_ci,
        method=chosen,
        loss_bound=B,
        U_components={k: (None if v != v else float(v)) for k, v in components.items()},
        diagnostics={
            **diag,
            "margin_gamma": float(margin_gamma),
            "pass_rule": f"U < -{margin_gamma}",
        },
        gate_name=gate_name,
        note=(
            "CRR-Boot = percentile bootstrap UCB (empirical recovery gate only). "
            "CRR-Formal = Hoeffding UCB (finite-sample control under |d_i|≤B). "
            "Reserve 'certified' for Formal; Boot 'passes' iff U_Boot < −γ. "
            "Do not conflate the two."
        ),
    )


def certify_both_gates(
    y: np.ndarray,
    p_candidate: np.ndarray,
    p_ref: np.ndarray,
    patient_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 7,
    eps: float = 1e-6,
) -> dict:
    """Return paired CRR-Boot and CRR-Formal certificates + clipping sensitivity."""
    boot = certify_recovery(
        y, p_candidate, p_ref, patient_ids=patient_ids,
        alpha=alpha, n_boot=n_boot, seed=seed, method="bootstrap", eps=eps,
    )
    formal = certify_recovery(
        y, p_candidate, p_ref, patient_ids=patient_ids,
        alpha=alpha, n_boot=0, seed=seed, method="hoeffding", eps=eps,
    )
    return {
        "crr_boot": boot.to_dict(),
        "crr_formal": formal.to_dict(),
        "clipping_sensitivity": clipping_sensitivity(
            y, p_candidate, p_ref, patient_ids=patient_ids, alpha=alpha, n_boot=n_boot, seed=seed
        ),
        "deploy_policy": "CRR-Boot",  # operational default
        "note": (
            "Operational deployment uses CRR-Boot only. CRR-Formal is reported "
            "as the finite-sample certificate; it is not the deploy gate."
        ),
    }


def certify_recovery(
    y: np.ndarray,
    p_candidate: np.ndarray,
    p_ref: np.ndarray,
    patient_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 7,
    method: str = "bootstrap",
    eps: float = 1e-6,
    margin_gamma: float = 0.0,
) -> CertificationResult:
    """One-sided UCB test that E[L_π − L_ref] < −γ (γ=0 → classical <0)."""
    d = case_losses(y, p_candidate, eps=eps) - case_losses(y, p_ref, eps=eps)
    return certify_from_differences(
        d,
        patient_ids=patient_ids,
        alpha=alpha,
        n_boot=n_boot,
        seed=seed,
        method=method,
        eps=eps,
        margin_gamma=margin_gamma,
    )


def certify_recovery_bounded(
    y: np.ndarray,
    p_candidate: np.ndarray,
    p_ref: np.ndarray,
    alpha: float = 0.05,
    eps: float = 1e-6,
) -> CertificationResult:
    """Hoeffding-only convenience wrapper (corrected radius)."""
    return certify_recovery(
        y, p_candidate, p_ref, alpha=alpha, method="hoeffding", eps=eps, n_boot=0
    )


def apply_certification(
    cert: CertificationResult,
    p_candidate: np.ndarray,
    p_ref: np.ndarray,
    p_fallback: np.ndarray | None = None,
    fallback_name: str = "ref",
) -> dict:
    """Return deployed probabilities under CRR gate."""
    if cert.certified:
        return {
            "p": np.asarray(p_candidate, dtype=float).copy(),
            "deployed": "candidate",
            "certified": True,
            "B_cert": cert.B_cert,
            "U": cert.U,
            "mean_D": cert.mean_D,
            "fallback": None,
        }
    if p_fallback is not None and fallback_name != "ref":
        return {
            "p": np.asarray(p_fallback, dtype=float).copy(),
            "deployed": fallback_name,
            "certified": False,
            "B_cert": 0.0,
            "U": cert.U,
            "mean_D": cert.mean_D,
            "fallback": fallback_name,
        }
    return {
        "p": np.asarray(p_ref, dtype=float).copy(),
        "deployed": "ref",
        "certified": False,
        "B_cert": 0.0,
        "U": cert.U,
        "mean_D": cert.mean_D,
        "fallback": "ref",
    }
