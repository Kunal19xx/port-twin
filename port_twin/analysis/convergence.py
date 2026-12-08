"""Replication convergence. Gist §6 health."""
from __future__ import annotations

import math

import numpy as np


def relative_half_width(values: np.ndarray, confidence: float = 0.95) -> float:
    """t-CI half-width / |mean|."""
    from scipy import stats

    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n < 2:
        return float("nan")
    mean = float(np.mean(v))
    if mean == 0.0:
        return float("inf")
    sd = float(np.std(v, ddof=1))
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1))
    return float(t_crit * sd / math.sqrt(n) / abs(mean))


def required_replications(pilot: np.ndarray, target_rel_hw: float = 0.05, confidence: float = 0.95) -> int:
    """Sequential-procedure estimate of n so that relative half-width <= target."""
    from scipy import stats

    v = np.asarray(pilot, dtype=float).ravel()
    v = v[np.isfinite(v)]
    n = int(v.size)
    if n < 2:
        raise ValueError("pilot needs at least 2 finite observations")
    mean = float(np.mean(v))
    sd = float(np.std(v, ddof=1))
    target_abs = target_rel_hw * abs(mean)
    if target_abs <= 0.0:
        raise ValueError("target_rel_hw * |mean| must be positive")
    if sd == 0.0:
        return 1
    # Fixed-point iteration: n = ceil((t_{conf/2, n-1} * sd / target_abs)^2), starting from the
    # pilot size (t depends on n, so iterate until the estimate is stable).
    n_est = max(2, n)
    for _ in range(200):
        t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, n_est - 1))
        needed = int(math.ceil((t_crit * sd / target_abs) ** 2))
        if needed <= n_est:
            return max(1, n_est)
        n_est = needed
    return n_est