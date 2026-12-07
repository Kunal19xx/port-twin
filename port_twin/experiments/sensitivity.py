"""Sensitivity analysis. Gist §7."""
from __future__ import annotations

import pandas as pd


def one_at_a_time(base_cfg, parameters: dict, kpi: str, reps: int, delta: float = 0.1) -> pd.DataFrame:
    """Perturb each parameter +-delta (relative) with CRN; return effect on KPI (tornado data: low, high, swing)."""
    raise NotImplementedError("sensitivity.one_at_a_time")


def sobol_indices(base_cfg, parameters: dict, kpi: str, n_samples: int, reps: int) -> pd.DataFrame:
    """Global S1/ST via SALib (Saltelli sampling) over parameter ranges; replications averaged per design point."""
    raise NotImplementedError("sensitivity.sobol_indices")


def tornado_plot(df: pd.DataFrame, path: str) -> None:
    """Save tornado chart."""
    raise NotImplementedError("sensitivity.tornado_plot")
