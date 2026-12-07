"""Replication convergence. Gist §6 health."""
from __future__ import annotations

import numpy as np


def relative_half_width(values: np.ndarray, confidence: float = 0.95) -> float:
    """t-CI half-width / |mean|."""
    raise NotImplementedError("analysis.convergence.relative_half_width")


def required_replications(pilot: np.ndarray, target_rel_hw: float = 0.05, confidence: float = 0.95) -> int:
    """Sequential-procedure estimate of n so that relative half-width <= target."""
    raise NotImplementedError("analysis.convergence.required_replications")
