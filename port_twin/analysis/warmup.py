"""Warm-up detection. Gist §7, A-20."""
from __future__ import annotations

import numpy as np


def mser5_truncation(series: np.ndarray) -> int:
    """MSER-5 truncation index (batch means of 5; minimise marginal standard error). Return observations to drop."""
    raise NotImplementedError("analysis.warmup.mser5_truncation")


def welch_curve(replication_series: list, window: int = 10) -> np.ndarray:
    """Welch moving-average of the across-replication mean (for plots in the report)."""
    raise NotImplementedError("analysis.warmup.welch_curve")
