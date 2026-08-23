"""Patient-block bootstrap one-sided UCB variants for CRR-Boot."""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
from scipy import stats

BootVariant = Literal[
    "percentile",
    "studentized",
    "bca",
    "t_one_sided",
    "median_boot",
    "wilcoxon",
]

BOOT_VARIANTS: tuple[str, ...] = (
    "percentile",
    "studentized",
    "bca",
    "t_one_sided",
    "median_boot",
    "wilcoxon",
)


def _block_setup(
    d: np.ndarray,
    patient_ids: Optional[np.ndarray],
) -> tuple[np.ndarray, dict]:
    n = len(d)
    if patient_ids is None:
        unique = np.arange(n)
        block_index = {int(i): np.array([i]) for i in unique}
    else:
        patient_ids = np.asarray(patient_ids)
        unique = np.unique(patient_ids)
        block_index = {pid: np.where(patient_ids == pid)[0] for pid in unique}
    return unique, block_index


def block_bootstrap_statistics(
    d: np.ndarray,
    *,
    patient_ids: Optional[np.ndarray] = None,
    n_boot: int = 1000,
    seed: int = 7,
    stat: str = "mean",
) -> np.ndarray:
    """Patient-block bootstrap replicates of a scalar statistic."""
    d = np.asarray(d, dtype=float)
    unique, block_index = _block_setup(d, patient_ids)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([block_index[pid] for pid in sampled])
        if stat == "mean":
            boots[b] = float(np.mean(d[idx]))
        elif stat == "median":
            boots[b] = float(np.median(d[idx]))
        else:
            raise ValueError(f"unknown stat: {stat}")
    return boots


def _jackknife_means(
    d: np.ndarray,
    patient_ids: Optional[np.ndarray],
) -> np.ndarray:
    d = np.asarray(d, dtype=float)
    unique, block_index = _block_setup(d, patient_ids)
    jacks = []
    for pid in unique:
        leave_out = np.ones(len(d), dtype=bool)
        leave_out[block_index[pid]] = False
        jacks.append(float(np.mean(d[leave_out])))
    return np.asarray(jacks, dtype=float)


def bootstrap_ucb(
    d: np.ndarray,
    *,
    patient_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 7,
    variant: BootVariant = "percentile",
) -> tuple[float, str]:
    """One-sided upper confidence bound on E[D] (or location for Wilcoxon).

    Returns (U, method_tag). Pass the CRR gate iff U < -margin_gamma.
    """
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan"), variant

    mean_d = float(np.mean(d))

    if variant == "percentile":
        boots = block_bootstrap_statistics(
            d, patient_ids=patient_ids, n_boot=n_boot, seed=seed, stat="mean"
        )
        return float(np.quantile(boots, 1.0 - alpha)), "percentile_bootstrap_ucb"

    if variant == "studentized":
        boots = block_bootstrap_statistics(
            d, patient_ids=patient_ids, n_boot=n_boot, seed=seed, stat="mean"
        )
        se_boot = float(np.std(boots, ddof=1))
        if se_boot < 1e-15:
            return mean_d, "studentized_bootstrap_ucb"
        t_boot = (boots - mean_d) / se_boot
        return float(mean_d + np.quantile(t_boot, 1.0 - alpha) * se_boot), "studentized_bootstrap_ucb"

    if variant == "bca":
        boots = block_bootstrap_statistics(
            d, patient_ids=patient_ids, n_boot=n_boot, seed=seed, stat="mean"
        )
        prop = float(np.mean(boots < mean_d))
        prop = float(np.clip(prop, 1e-6, 1.0 - 1e-6))
        z0 = float(stats.norm.ppf(prop))
        jacks = _jackknife_means(d, patient_ids)
        j_mean = float(np.mean(jacks))
        diffs = j_mean - jacks
        num = float(np.sum(diffs**3))
        den = float(6.0 * (np.sum(diffs**2) ** 1.5))
        a = num / den if abs(den) > 1e-15 else 0.0
        za = float(stats.norm.ppf(1.0 - alpha))
        denom = 1.0 - a * (z0 + za)
        if abs(denom) < 1e-8:
            adj = z0 + za
        else:
            adj = z0 + (z0 + za) / denom
        p_adj = float(stats.norm.cdf(adj))
        p_adj = float(np.clip(p_adj, 1e-6, 1.0 - 1e-6))
        return float(np.quantile(boots, p_adj)), "bca_bootstrap_ucb"

    if variant == "t_one_sided":
        if n <= 1:
            return mean_d, "one_sided_t_ucb"
        s = float(np.std(d, ddof=1))
        tcrit = float(stats.t.ppf(1.0 - alpha, df=n - 1))
        return mean_d + tcrit * s / math.sqrt(n), "one_sided_t_ucb"

    if variant == "median_boot":
        boots = block_bootstrap_statistics(
            d, patient_ids=patient_ids, n_boot=n_boot, seed=seed, stat="median"
        )
        return float(np.quantile(boots, 1.0 - alpha)), "median_block_bootstrap_ucb"

    if variant == "wilcoxon":
        passed, _ = wilcoxon_gate(d, alpha=alpha, margin_gamma=0.0)
        # Map p-value gate to a U surrogate for tables: pass ⇒ U = mean_d (may be < -γ).
        if passed:
            return mean_d, "wilcoxon_signed_rank"
        return float(np.max(d) + 1e-6), "wilcoxon_signed_rank"

    raise ValueError(f"unknown bootstrap variant: {variant}")


def wilcoxon_gate(
    d: np.ndarray,
    *,
    alpha: float = 0.05,
    margin_gamma: float = 0.0,
) -> tuple[bool, float]:
    """One-sided signed-rank test for median(D) < -margin_gamma."""
    d = np.asarray(d, dtype=float)
    if len(d) < 3 or np.allclose(d, d[0]):
        return False, float(np.mean(d)) if len(d) else float("nan")
    shifted = d + float(margin_gamma)
    try:
        res = stats.wilcoxon(shifted, alternative="less", zero_method="wilcox", method="auto")
        return bool(res.pvalue < alpha), float(np.mean(d))
    except ValueError:
        return False, float(np.mean(d))


def bootstrap_ucb_all_variants(
    d: np.ndarray,
    *,
    patient_ids: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    n_boot: int = 1000,
    seed: int = 7,
    margin_gamma: float = 0.0,
) -> dict[str, dict]:
    """Compute all bootstrap UCB variants and pass flags."""
    out = {}
    for i, variant in enumerate(BOOT_VARIANTS):
        U, tag = bootstrap_ucb(
            d,
            patient_ids=patient_ids,
            alpha=alpha,
            n_boot=n_boot,
            seed=seed + 17 * i,
            variant=variant,  # type: ignore[arg-type]
        )
        if variant == "wilcoxon":
            passes, _ = wilcoxon_gate(d, alpha=alpha, margin_gamma=margin_gamma)
        else:
            passes = bool(U < -margin_gamma) if U == U else False
        out[variant] = {
            "U": float(U),
            "method": tag,
            "passes": passes,
            "B_cert": float(max(0.0, -U - margin_gamma)) if U == U else 0.0,
        }
    return out
