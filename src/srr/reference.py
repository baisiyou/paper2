"""Reference model selection under the CRR protocol."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .eom import case_losses

PRIMARY = ("lr", "gbm", "mlp")


def select_reference(
    probs_cal: Dict[str, np.ndarray],
    y_cal: np.ndarray,
    *,
    configured: Optional[str] = None,
    primary: tuple[str, ...] = PRIMARY,
) -> tuple[str, str]:
    """Pick the reference baseline.

    Rule (fixed before Cert/Test):
      1. If ``configured`` is set and present in ``probs_cal``, use it.
      2. Else argmin Cal NLL among ``primary`` after isotonic calibration.

    Returns (ref_name, rule_description).
    """
    names = [n for n in primary if n in probs_cal]
    if not names:
        raise ValueError("No primary models in calibrated predictions")

    if configured and configured in probs_cal:
        return configured, f"config:{configured}"

    best, best_nll = names[0], float("inf")
    for n in names:
        nll = float(case_losses(y_cal, probs_cal[n]).mean())
        if nll < best_nll:
            best, best_nll = n, nll
    return best, f"cal_nll_argmin({best})"
