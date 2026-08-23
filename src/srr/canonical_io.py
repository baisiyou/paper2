"""Canonical run I/O: single source of truth for paper tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

CANONICAL_RUN = {
    "run_id": "canonical-v2",
    "seed_metabric": 7,
    "seed_tcga": 7,
    "seed_ispy1": 7,
    "mlp_early_stopping": False,
    "note": (
        "Patient-level holdout summaries in outputs/*/summary.json (MLP "
        "early_stopping=False, max_iter=500). cert_d archived from summary, "
        "not re-fit. All Cert scalars must match these files."
    ),
}

SUMMARY_PATHS: dict[str, Path] = {
    "Synthetic": ROOT / "outputs" / "summary.json",
    "METABRIC": ROOT / "outputs" / "metabric" / "summary.json",
    "TCGA-BRCA": ROOT / "outputs" / "tcga_brca" / "summary.json",
    "I-SPY1": ROOT / "outputs" / "ispy1" / "summary.json",
}

CONFIG_PATHS: dict[str, Path] = {
    "Synthetic": ROOT / "configs" / "default.yaml",
    "METABRIC": ROOT / "configs" / "metabric.yaml",
    "TCGA-BRCA": ROOT / "configs" / "tcga.yaml",
    "I-SPY1": ROOT / "configs" / "ispy1.yaml",
}

CERT_D_PATHS: dict[str, Path] = {
    "METABRIC": ROOT / "outputs" / "canonical" / "cert_d_metabric.npy",
    "TCGA-BRCA": ROOT / "outputs" / "canonical" / "cert_d_tcga.npy",
}


def load_summary(cohort: str) -> dict[str, Any]:
    path = SUMMARY_PATHS[cohort]
    if not path.exists():
        raise FileNotFoundError(f"missing canonical summary: {path}")
    return json.loads(path.read_text())


def load_patient_level(cohort: str) -> dict[str, Any]:
    return load_summary(cohort)["patient_level"]


def cert_scalars(pl: dict[str, Any]) -> dict[str, float | int]:
    """Cert-level scalars synchronized with clinical_cert / d_diagnostics."""
    boot = pl.get("certification") or {}
    d = pl.get("d_diagnostics") or {}
    mean_d = float(d.get("mean", boot.get("mean_D", float("nan"))))
    u_boot = float(pl.get("U_boot", boot.get("U", float("nan"))))
    u_formal = float(pl.get("U_formal", (pl.get("certification_formal") or {}).get("U", float("nan"))))
    return {
        "n_cert": int(pl.get("n_cert", d.get("n", 0))),
        "mean_D": mean_d,
        "U_boot": u_boot,
        "U_formal": u_formal,
        "max_abs_d": float(d.get("max_abs", float("nan"))),
        "hoeffding_radius": float(d.get("hoeffding_radius", float("nan"))),
        "ref_name": str(pl.get("ref_name", "")),
    }


def load_cert_d(cohort: str, *, rtol: float = 0.002, kind: str = "nll") -> np.ndarray | None:
    """Load cert_d (NLL) or cert_d_brier from summary / archive."""
    pl = load_patient_level(cohort)
    key = "cert_d" if kind == "nll" else "cert_d_brier"
    raw = pl.get(key)
    if raw:
        d = np.asarray(raw, dtype=float)
    elif kind == "nll":
        path = CERT_D_PATHS.get(cohort)
        if path is None or not path.exists():
            return None
        d = np.load(path)
    else:
        return None
    if kind == "nll":
        target = cert_scalars(pl)["mean_D"]
        if np.isfinite(target) and abs(float(np.mean(d)) - target) > rtol * max(
            abs(target), 1e-6
        ):
            return None
    return d


def hoeffding_radius(n: int, alpha: float = 0.05, B: float = 13.815510557964274) -> float:
    import math

    if n <= 0:
        return float("nan")
    return float(B * math.sqrt(2.0 * math.log(1.0 / alpha) / n))
