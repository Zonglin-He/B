"""Candidate-level reliability used by TRACE."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import TRACE_ROLES


@dataclass(frozen=True)
class ReliabilityScore:
    """The three quantities reported for one TRACE candidate."""

    quality: float
    dominance: float
    reliability: float


def trace_reliability(
    target_support: float,
    counterfactual_support: float,
    residual_support: float | None,
    role: str,
) -> ReliabilityScore:
    """Compute TRACE reliability from the candidate intervention responses.

    Quality is the weaker of target-preserved and context-perturbed support.
    For a thing candidate, reliability is further reduced only when residual
    context support exceeds target support. Stuff and background candidates
    keep the shared quality because their evidence is spatially distributed.
    """

    if role not in TRACE_ROLES:
        raise ValueError(f"Unknown TRACE class role: {role}")

    target = float(np.clip(target_support, 0.0, 1.0))
    counterfactual = float(np.clip(counterfactual_support, 0.0, 1.0))
    quality = min(target, counterfactual)

    if role == "thing":
        if residual_support is None:
            raise ValueError("Thing candidates require residual-context support")
        residual = float(np.clip(residual_support, 0.0, 1.0))
        dominance = max(residual - target, 0.0)
    else:
        dominance = 0.0

    reliability = quality * (1.0 - dominance)
    return ReliabilityScore(
        quality=quality,
        dominance=dominance,
        reliability=float(np.clip(reliability, 0.0, 1.0)),
    )
