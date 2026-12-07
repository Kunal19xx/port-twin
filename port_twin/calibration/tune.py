"""Tune unobservable parameters until baseline KPIs match history. Gist §7."""
from __future__ import annotations


def tune_parameters(base_cfg, free_params: dict, history, objective_kpis: list, budget: int = 100) -> dict:
    """Minimise weighted relative error on calibration-period KPIs using CRN replications and a derivative-free
    optimiser (Nelder-Mead / CMA-ES); bounds from ``free_params`` {path: (lo, hi)}. NEVER touches hold-out data.
    Return {params, final_error, trace}; write calibrated overlay YAML."""
    raise NotImplementedError("calibration.tune.tune_parameters")
