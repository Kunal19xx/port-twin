"""Warm-up detection. Gist §7, A-20."""
from __future__ import annotations

import numpy as np

_BATCH = 5  # MSER-5: batch means of 5 observations
_MIN_BATCHES = 8  # keep at least this many full batches when scanning truncation points


def mser5_truncation(series: np.ndarray) -> int:
    """MSER-5 truncation index (batch means of 5; minimise marginal standard error). Return observations to drop.

    For each candidate truncation ``d`` the retained series ``x[d:]`` is split into batch means of 5.
    For every ``k`` the *marginal* standard error of the mean estimated from the batch means
    ``k..K`` is computed (suffix batches, sample variance / count); the truncation ``d`` that
    minimises the maximum marginal standard error over ``k`` is returned (0 if nothing to drop).
    Candidates stop once fewer than ``_MIN_BATCHES`` full batches remain (tail noise would
    otherwise dominate the minimum).
    """
    x = np.asarray(series, dtype=float).ravel()
    n = int(x.size)
    if n == 0:
        return 0
    best_d, best_mse = 0, float("inf")
    for d in range(0, max(n - 1, 0) - _MIN_BATCHES * _BATCH + 1):
        k_max = (n - d) // _BATCH
        if k_max < _MIN_BATCHES:
            break
        means = np.array([x[d + _BATCH * j: d + _BATCH * (j + 1)].mean() for j in range(k_max)])
        # prefix sums for O(1) suffix statistics
        c0 = np.concatenate(([0.0], np.cumsum(np.ones(k_max))))
        c1 = np.concatenate(([0.0], np.cumsum(means)))
        c2 = np.concatenate(([0.0], np.cumsum(means * means)))
        mse_d = 0.0
        # keep at least half of the batches: tiny-count suffixes are pure estimator noise
        for k in range(1, k_max // 2 + 1):
            cnt = c0[k_max] - c0[k - 1]
            m1 = c1[k_max] - c1[k - 1]
            m2 = c2[k_max] - c2[k - 1]
            var = (m2 - m1 * m1 / cnt) / (cnt - 1.0)  # sample variance of the batch means
            mse = max(0.0, var / cnt)  # squared standard error of their mean
            mse_d = max(mse_d, mse)
        if mse_d < best_mse:
            best_mse, best_d = mse_d, d
    return best_d


def welch_curve(replication_series: list, window: int = 10) -> np.ndarray:
    """Welch moving-average of the across-replication mean (for plots in the report).

    Stacks the replications, averages across them per time step, then smooths with a triangular
    (Welch) kernel of size ``window`` (discrete convolution of a box with itself), normalised with
    shrink-at-edges (divided by the overlapping kernel mass) so constant series stay constant.
    Output has the length of one replication.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if not len(replication_series):
        return np.array([])
    stack = np.asarray([np.asarray(s, dtype=float).ravel() for s in replication_series])
    if stack.ndim != 2 or not stack.shape[0]:
        return np.array([])
    series = stack.mean(axis=0)
    kernel = np.convolve(np.ones(window), np.ones(window))  # triangular, length 2*window-1
    num = np.convolve(series, kernel)
    den = np.convolve(np.ones(len(series)), kernel)
    edge = len(kernel) // 2  # crop the 'same' window with shrink-at-edges
    return (num / den)[edge:edge + len(series)]