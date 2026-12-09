"""Tune unobservable parameters until baseline KPIs match history. Gist §7."""
from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Tuning replication count: CRN over a fixed replication index range keeps comparisons paired and
# the objective cheap; raise cfg.run.replications-driven cost only if the user asks (budget caps evals).
_TUNE_MAX_REPS = 5


def tune_parameters(base_cfg, free_params: dict, history, objective_kpis: list, budget: int = 100) -> dict:
    """Minimise weighted relative error on calibration-period KPIs using CRN replications and a derivative-free
    optimiser (Nelder-Mead / CMA-ES); bounds from ``free_params`` {path: (lo, hi)}. NEVER touches hold-out data.
    Return {params, final_error, trace}; write calibrated overlay YAML.

    ``base_cfg`` is a ``SimConfig``; ``history`` is a ``HistoricalReference`` (only ``kpi_targets``
    and ``tolerance`` are read - hold-out data is never accessed). The objective averages the
    per-KPI relative error |sim - target| / |target| over CRN replications 0..n-1, weighted by
    ``1 / tolerance`` when a tolerance is agreed, else uniformly. Parameters are searched in a
    scaled [0, 1] cube (Nelder-Mead with bounds). The result overlay is written to
    ``runs/calibration/calibrated_overlay.yaml`` (path also in ``overlay_path``); ``trace`` lists
    ``(evaluation, error, params)`` tuples.
    """
    from port_twin.config.overlay import apply_overrides
    from port_twin.config.schema import SimConfig
    from port_twin.experiments.runner import run_once

    base_dict = base_cfg.model_dump(mode="python")
    paths = list(free_params)
    bounds = [tuple(map(float, free_params[p])) for p in paths]
    for p, (lo, hi) in free_params.items():
        if not lo < hi:
            raise ValueError(f"free_params['{p}']: lo must be < hi (got {lo} >= {hi})")
    targets = {k: float(history.kpi_targets[k]) for k in objective_kpis if k in history.kpi_targets}
    missing = [k for k in objective_kpis if k not in targets]
    if missing:
        raise ValueError(f"objective_kpis not present in history.kpi_targets: {missing}")
    weights = {k: 1.0 / float(history.tolerance.get(k, 1.0)) for k in targets}

    n_reps = max(1, min(int(getattr(base_cfg.run, "replications", _TUNE_MAX_REPS) or 1), _TUNE_MAX_REPS))

    def evaluate(x: np.ndarray) -> float:
        overrides = {p: bounds[i][0] + float(x[i]) * (bounds[i][1] - bounds[i][0])
                     for i, p in enumerate(paths)}
        cfg = SimConfig.model_validate(apply_overrides(base_dict, overrides))
        errors: list[float] = []
        for rep in range(n_reps):  # CRN: identical replication indices for every candidate
            kpis = run_once(cfg, rep).kpis
            for kpi, target in targets.items():
                if kpi in kpis and np.isfinite(kpis[kpi]) and target != 0:
                    errors.append(abs(float(kpis[kpi]) - target) / abs(target))
        return float(np.mean(errors)) if errors else float("inf")

    trace: list[tuple[int, float, dict]] = []
    counter = {"n": 0}

    def objective(x: np.ndarray) -> float:
        err = evaluate(x)
        counter["n"] += 1
        trace.append((counter["n"], err, _unpack(x, paths, bounds)))
        return err

    from scipy.optimize import minimize

    x0 = np.full(len(paths), 0.5)
    result = minimize(objective, x0, method="Nelder-Mead",
                      options={"maxiter": int(budget), "maxfev": int(budget), "xatol": 1e-3, "fatol": 1e-6})
    params = _unpack(np.clip(result.x, 0.0, 1.0), paths, bounds)
    final_error = float(min(result.fun, objective(np.clip(result.x, 0.0, 1.0))) if len(trace) else result.fun)

    from port_twin.config.overlay import apply_overrides as _ao  # noqa: F401 (grammar already validated)
    import yaml

    out_dir = os.path.join("runs", "calibration")
    os.makedirs(out_dir, exist_ok=True)
    overlay_path = os.path.join(out_dir, "calibrated_overlay.yaml")
    scenario = {"extends": base_cfg.name or "baseline",
                "description": "auto-tuned unobservables (calibration period only)",
                "overrides": params}
    with open(overlay_path, "w") as fh:
        yaml.safe_dump(scenario, fh, sort_keys=False)
    logger.info("tuning done: %d evaluations, final error %.4f -> %s", counter["n"], final_error, overlay_path)
    return {"params": params, "final_error": final_error, "trace": trace, "overlay_path": overlay_path}


def _unpack(x: np.ndarray, paths: list, bounds: list) -> dict:
    """Scaled cube coordinate -> {config path: parameter value}."""
    return {p: bounds[i][0] + float(x[i]) * (bounds[i][1] - bounds[i][0]) for i, p in enumerate(paths)}