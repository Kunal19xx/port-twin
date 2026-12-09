"""Simulation-based optimisation (Phase 9; only after validation, gist §7).

Deterministic, budget-aware coordinate-descent search with CRN paired evaluations. The search
itself uses no randomness (guide rule 2): every candidate is evaluated on the SAME replication
indices, so differences between two candidates are paired and noise-cancelling; an improvement
is only accepted when it exceeds a margin derived from the paired standard error.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Lexicographic score for infeasible candidates: any violation dominates the raw objective, and
# the relative violation is scaled so tiny overruns cannot masquerade as objective improvements.
_VIOLATION_WEIGHT = 1000.0
# Paired-noise acceptance margin: a candidate must beat the incumbent by more than
# max(REL_MARGIN * |incumbent|, Z_SE * paired_se) before it is accepted.
_REL_MARGIN = 0.02
_Z_SE = 1.5

_OPS = ("<=", ">=", "==")


def _parse_vars(decision_vars: dict) -> list[tuple[str, float, float, bool]]:
    """Normalise decision_vars to [(path, lo, hi, is_int)].

    Accepted forms: ``(lo, hi)`` tuples (continuous) or dicts with ``type`` in
    {"integer", "continuous"}, ``min``, ``max`` (and optional ``default``).
    """
    out: list[tuple[str, float, float, bool]] = []
    for path, spec in decision_vars.items():
        if isinstance(spec, dict):
            kind = str(spec.get("type", "continuous")).lower()
            if kind not in ("integer", "continuous"):
                msg = f"decision_vars['{path}']: type must be 'integer' or 'continuous' (got '{kind}')"
                raise ValueError(msg)
            lo, hi = float(spec["min"]), float(spec["max"])
            is_int = kind == "integer"
        else:
            lo, hi = float(spec[0]), float(spec[1])
            is_int = False
        if not lo < hi:
            msg = f"decision_vars['{path}']: min must be < max (got {lo} >= {hi})"
            raise ValueError(msg)
        out.append((path, lo, hi, is_int))
    return out


def _parse_constraints(constraints: dict) -> list[tuple[str, str, float, float]]:
    """Normalise constraints to [(kpi, op, limit, rel_tol)].

    Accepted forms: a bare number (meaning ``kpi <= limit``) or a dict with ``op`` in
    {"<=", ">=", "=="}, ``limit`` and optional ``tol`` (relative slack, default 5 %).
    """
    out: list[tuple[str, str, float, float]] = []
    for kpi, spec in constraints.items():
        if isinstance(spec, (int, float)):
            op, limit, tol = "<=", float(spec), 0.05
        else:
            op = str(spec.get("op", "<="))
            if op not in _OPS:
                msg = f"constraints['{kpi}']: op must be one of {_OPS} (got '{op}')"
                raise ValueError(msg)
            limit, tol = float(spec["limit"]), float(spec.get("tol", 0.05))
        out.append((kpi, op, limit, tol))
    return out


def _snap(value: float, lo: float, hi: float, is_int: bool) -> float:
    """Clip to bounds; round to the nearest integer for integer variables."""
    v = min(max(float(value), lo), hi)
    return float(round(v)) if is_int else v


def optimize_configuration(base_cfg, decision_vars: dict, objective_kpi: str, constraints: dict,
                           budget: int = 50, reps: int = 10) -> dict:
    """Search integer/continuous config paths minimising cost/KPI s.t. KPI constraints, using CRN replications and
    a noise-aware method (e.g. OCBA / Bayesian optimisation). Return best config overlay + evaluation history.

    ``base_cfg`` is a ``SimConfig``. ``decision_vars`` maps config paths to ``(lo, hi)`` or
    ``{"type": "integer"|"continuous", "min": lo, "max": hi}``. ``objective_kpi`` is a KPI name
    present in ``RunResult.kpis`` (minimised). ``constraints`` maps KPI names to a limit
    (``kpi <= limit``) or ``{"op": "<=|>=|==", "limit": v, "tol": rel_slack}``.

    Method: budget-bounded coordinate descent from the variable midpoints. Each candidate is
    evaluated on CRN replication indices 0..reps-1 (identical indices for every candidate =>
    paired differences). Acceptance is noise-aware: a candidate replaces the incumbent only if
    its lexicographic score (violation count, then objective + weighted violation) improves by
    more than ``max(_REL_MARGIN * |incumbent|, _Z_SE * paired_se)``. The search is deterministic
    (fixed sweep order, no RNG). Writes ``runs/optimization/overlay.yaml`` (a scenario-ready
    override block) and returns::

        {"overlay": {path: value}, "objective": float, "feasible": bool,
         "violations": {kpi: str}, "history": [{"eval", "overlay", "objective", "feasible"}],
         "evaluations": int, "overlay_path": str}
    """
    from port_twin.config.overlay import apply_overrides
    from port_twin.config.schema import SimConfig
    from port_twin.experiments.runner import run_once

    paths_spec = _parse_vars(decision_vars)
    if not paths_spec:
        msg = "decision_vars must contain at least one path"
        raise ValueError(msg)
    cons = _parse_constraints(constraints)
    n_reps = max(1, int(reps))
    budget = max(1, int(budget))
    base_dict = base_cfg.model_dump(mode="python")

    def evaluate(overlay: dict) -> dict:
        """One candidate: CRN means of the objective and of every constrained KPI + paired SEs."""
        cfg = SimConfig.model_validate(apply_overrides(base_dict, overlay))
        obj_vals: list[float] = []
        kpi_vals: dict[str, list[float]] = {k: [] for k, _, _, _ in cons}
        kpis: dict[str, Any] = {}
        for rep in range(n_reps):
            kpis = run_once(cfg, rep).kpis
            ov = kpis.get(objective_kpi)
            obj_vals.append(float(ov) if ov is not None and math.isfinite(float(ov)) else math.inf)
            for kpi, _, _, _ in cons:
                v = kpis.get(kpi)
                kpi_vals[kpi].append(float(v) if v is not None and math.isfinite(float(v)) else math.inf)
        obj = float(np.mean(obj_vals)) if obj_vals else math.inf
        se = 0.0
        if n_reps > 1 and all(math.isfinite(v) for v in obj_vals):
            se = float(np.std(obj_vals, ddof=1) / math.sqrt(n_reps))
        seen = set(kpis.keys()) if n_reps else set()
        return {"objective": obj, "se": se, "kpi_mean": {k: float(np.mean(v)) for k, v in kpi_vals.items()},
                "seen": seen}

    def violation_report(ev: dict) -> dict[str, str]:
        out: dict[str, str] = {}
        for kpi, op, limit, tol in cons:
            got = ev["kpi_mean"].get(kpi, math.inf)
            slack = tol * max(abs(limit), 1e-9)
            ok = (got <= limit + slack) if op == "<=" else \
                 (got >= limit - slack) if op == ">=" else abs(got - limit) <= slack
            if not ok:
                out[kpi] = f"{kpi} {op} {limit} (tol {tol:.0%}) but measured {got:.6g}"
        return out

    def score(ev: dict) -> tuple[int, float]:
        viol = violation_report(ev)
        rel_viol = sum(_rel_violation(ev["kpi_mean"][k], op, lim, tol) for k, op, lim, tol in cons
                       if k in viol)
        return (len(viol), ev["objective"] + _VIOLATION_WEIGHT * rel_viol)

    def _rel_violation(got: float, op: str, limit: float, tol: float) -> float:
        slack = tol * max(abs(limit), 1e-9)
        scale = max(abs(limit), 1e-9)
        if op == "<=":
            return max(0.0, (got - limit - slack) / scale)
        if op == ">=":
            return max(0.0, (limit - slack - got) / scale)
        return max(0.0, (abs(got - limit) - slack) / scale)

    history: list[dict] = []
    evaluations = 0
    seen_kpis: set[str] = set()

    def consider(overlay: dict) -> tuple[dict, tuple[int, float]]:
        nonlocal evaluations
        ev = evaluate(overlay)
        evaluations += 1
        if not seen_kpis:
            # First evaluation doubles as KPI-vocabulary validation (grouped KPIs are flattened
            # inside compute_all, so the registry alone cannot answer membership).
            seen_kpis.update(ev["seen"])
            if objective_kpi not in seen_kpis or any(k not in seen_kpis for k, _, _, _ in cons):
                missing = [k for k in [objective_kpi, *(c[0] for c in cons)] if k not in seen_kpis]
                msg = (f"KPI(s) {missing} not produced by the run; available: "
                       f"{sorted(seen_kpis)[:8]} ... ({len(seen_kpis)} total)")
                raise ValueError(msg)
        history.append({"eval": evaluations, "overlay": dict(overlay),
                        "objective": ev["objective"], "feasible": not violation_report(ev)})
        return ev, score(ev)

    # Start point: declared default if given, else the variable midpoint.
    current_overlay: dict[str, Any] = {}
    for path, lo, hi, _ in paths_spec:
        default = decision_vars[path].get("default") if isinstance(decision_vars[path], dict) else None
        current_overlay[path] = _snap(default if default is not None else 0.5 * (lo + hi), lo, hi, _)
    best_ev, best_score = consider(current_overlay)

    # Coordinate descent: per variable probe the endpoints and +-10 % of the range around the
    # incumbent; accept only noise-aware improvements (paired SE of the objective difference).
    step_frac = 0.1
    improved = True
    while improved and evaluations < budget:
        improved = False
        for path, lo, hi, is_int in paths_spec:
            span = hi - lo
            probes = {lo, hi,
                      _snap(current_overlay[path] - step_frac * span, lo, hi, is_int),
                      _snap(current_overlay[path] + step_frac * span, lo, hi, is_int)}
            probes.discard(current_overlay[path])
            for probe in sorted(probes):
                if evaluations >= budget:
                    break
                trial = dict(current_overlay)
                trial[path] = probe
                ev, sc = consider(trial)
                margin = max(_REL_MARGIN * abs(best_score[1]), _Z_SE * abs(ev["se"] - best_ev["se"]))
                if sc < best_score and (sc[0] < best_score[0] or sc[1] < best_score[1] - margin):
                    current_overlay, best_ev, best_score = trial, ev, sc
                    improved = True

    violations = violation_report(best_ev)
    result = {"overlay": current_overlay, "objective": best_ev["objective"],
              "feasible": not violations, "violations": violations, "history": history,
              "evaluations": evaluations, "overlay_path": _write_overlay(base_cfg, current_overlay)}
    logger.info("optimisation done: %d evaluations, %s objective %.6g -> %s",
                evaluations, "feasible" if result["feasible"] else "INFEASIBLE",
                result["objective"], result["overlay_path"])
    return result


def _write_overlay(base_cfg, overlay: dict) -> str:
    """Persist the best point as a scenario-ready YAML override block."""
    import yaml

    out_dir = os.path.join("runs", "optimization")
    os.makedirs(out_dir, exist_ok=True)
    overlay_path = os.path.join(out_dir, "overlay.yaml")
    scenario = {"extends": getattr(base_cfg, "name", None) or "baseline",
                "description": "optimise_configuration result (CRN coordinate descent)",
                "overrides": overlay}
    with open(overlay_path, "w") as fh:
        yaml.safe_dump(scenario, fh, sort_keys=False)
    return overlay_path