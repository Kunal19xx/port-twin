"""Statistical validation tests. Gist §7 Validation."""
from __future__ import annotations

import numpy as np


def ks_compare(sim_samples: np.ndarray, hist_samples: np.ndarray) -> dict:
    """Two-sample KS: statistic, p-value; plus Wasserstein distance and quantile table (effect size)."""
    raise NotImplementedError("validation.statistical.ks_compare")


def within_tolerance(sim_mean: float, ci: tuple, observed: float, rel_tol: float) -> dict:
    """pass iff observed in CI or |sim-observed|/observed <= rel_tol; return reasoning dict."""
    raise NotImplementedError("validation.statistical.within_tolerance")
