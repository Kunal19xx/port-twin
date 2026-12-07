"""Fit distributions from history. Gist §7 Calibration; Phase 7."""
from __future__ import annotations

import numpy as np


def fit_distribution(data: np.ndarray, candidates: list[str]) -> dict:
    """MLE fit of each candidate family (scipy), rank by AIC and KS statistic; return
    {best:{dist,params}, table:[{dist,params,aic,ks_stat,ks_p}]}. Handle censored data via flag."""
    raise NotImplementedError("calibration.fit.fit_distribution")


def fit_config_distributions(history_dir: str, mapping: dict) -> dict:
    """mapping {config_path: (table, column, candidates)} -> {config_path: DistSpec-dict}, written to a
    calibrated overlay YAML (so calibration output is itself a scenario file)."""
    raise NotImplementedError("calibration.fit.fit_config_distributions")


def fit_failure_models(failures_df) -> dict:
    """MTBF/MTTR per equipment type with CIs; test exponential TTF assumption (A-15)."""
    raise NotImplementedError("calibration.fit.fit_failure_models")
