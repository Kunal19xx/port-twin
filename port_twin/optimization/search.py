"""Simulation-based optimisation (Phase 8; only after validation, gist §7)."""
from __future__ import annotations


def optimize_configuration(base_cfg, decision_vars: dict, objective_kpi: str, constraints: dict,
                           budget: int = 50, reps: int = 10) -> dict:
    """Search integer/continuous config paths minimising cost/KPI s.t. KPI constraints, using CRN replications and
    a noise-aware method (e.g. OCBA / Bayesian optimisation). Return best config overlay + evaluation history."""
    raise NotImplementedError("optimization.search.optimize_configuration")
