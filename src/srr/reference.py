"""Reference model selection under the CRR protocol."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .eom import case_losses

# Specialists eligible for routing / combination.
PRIMARY = ("lr", "gbm", "mlp")
# Incumbent candidacy excludes MLP (small-n Cal instability); prespecified.
INCUMBENT_FAMILY = ("lr", "gbm")


def select_reference(
    probs_cal: Dict[str, np.ndarray],
    y_cal: np.ndarray,
    *,
    configured: Optional[str] = None,
    primary: tuple[str, ...] = PRIMARY,
    incumbent_family: Sequence[str] = INCUMBENT_FAMILY,
) -> tuple[str, str]:
    """Pick the reference baseline.

    Prespecified rule (fixed before Cert/Test inspection):
      1. Compute Cal-NLL argmin among ``incumbent_family`` (default {lr, gbm})
         after isotonic calibration on Cal. MLP may be a specialist but is not
         an incumbent candidate.
      2. If ``configured`` is set, it must equal that argmin (or be an explicit
         sensitivity override recorded in the config comment); we still return
         the configured name so locked runs remain reproducible, and encode both
         in ``rule_description``.

    Returns (ref_name, rule_description).
    """
    fam = [n for n in incumbent_family if n in probs_cal]
    if not fam:
        # Fallback: any primary present.
        fam = [n for n in primary if n in probs_cal]
    if not fam:
        raise ValueError("No incumbent-family models in calibrated predictions")

    best, best_nll = fam[0], float("inf")
    for n in fam:
        nll = float(case_losses(y_cal, probs_cal[n]).mean())
        if nll < best_nll:
            best, best_nll = n, nll
    argmin_rule = f"cal_nll_argmin_family({','.join(fam)})={best}"

    if configured and configured in probs_cal:
        if configured != best:
            return configured, f"config:{configured};WARN_ne_{argmin_rule}"
        return configured, f"config:{configured};{argmin_rule}"

    return best, argmin_rule
