"""Stress test, break-even, Monte Carlo risk, recovery. Gist §5 'Analysis modes'."""
from __future__ import annotations

import pandas as pd


def stress_test(base_cfg, kpi: str, threshold: float, lo: float = 0.5, hi: float = 3.0, reps: int = 10,
                tol: float = 0.02) -> dict:
    """Bisection on ``demand.volume_scale`` for the smallest scale where mean KPI (CI-aware) crosses threshold.
    Return {breaking_scale, kpi_at_break, evaluations}. Monotonicity assumed and checked on endpoints."""
    raise NotImplementedError("analysis_modes.stress_test")


def break_even_search(base_cfg, param_path: str, kpi: str, target: float, lo: int, hi: int, reps: int = 20) -> dict:
    """Smallest integer value of ``param_path`` (e.g. cranes, berths) meeting ``kpi <= target`` (or >=), with CI;
    linear scan from lo for small ranges else bisection."""
    raise NotImplementedError("analysis_modes.break_even_search")


def monte_carlo_risk(base_cfg, event_templates: list, n_runs: int, kpi: str) -> pd.DataFrame:
    """Draw probabilistic disruption timelines (event.probability, start/duration distributions) per run;
    return KPI distribution, VaR95/CVaR95 of loss."""
    raise NotImplementedError("analysis_modes.monte_carlo_risk")
