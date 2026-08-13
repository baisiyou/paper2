"""Selective Recovery Routing (SRR) for breast-cancer recurrence risk."""

from .data import generate_synthetic_cohort, patient_level_split, admission_level_split
from .cohort_io import load_fused_csv, load_cohort_from_config
from .baselines import fit_baselines, calibrate_predictions
from .eom import build_eom_features, screen_subgroups
from .oracle import (
    oracle_losses,
    recoverable_gap,
    opportunity_decomposition,
    gap_closed_learnable,
)
from .router import fit_router, apply_router
from .metrics import evaluate_probs, paired_bootstrap_delta
from .ensembles import fit_ensembles, predict_ensembles

__all__ = [
    "generate_synthetic_cohort",
    "patient_level_split",
    "admission_level_split",
    "load_fused_csv",
    "load_cohort_from_config",
    "fit_baselines",
    "calibrate_predictions",
    "build_eom_features",
    "screen_subgroups",
    "oracle_losses",
    "recoverable_gap",
    "opportunity_decomposition",
    "fit_router",
    "apply_router",
    "evaluate_probs",
    "paired_bootstrap_delta",
    "fit_ensembles",
    "predict_ensembles",
]
