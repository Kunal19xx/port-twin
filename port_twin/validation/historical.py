"""Hold-out validation of baseline vs history. Phase 7 exit criterion."""
from __future__ import annotations


def validate_baseline(sim_replications, history) -> dict:
    """For each KPI in history.holdout_kpis: ``within_tolerance`` + KS on distributions (vessel waits, gate times,
    dwell) -> {kpi: result, 'overall_pass': bool}. Must use data NOT used in calibration."""
    raise NotImplementedError("validation.historical.validate_baseline")
