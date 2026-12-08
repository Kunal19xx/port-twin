"""Stress test, break-even, Monte Carlo risk, recovery. Gist §5 'Analysis modes'."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from port_twin.config.schema import EventCfg, SimConfig


def _apply_override(cfg: SimConfig, path: str, value) -> SimConfig:
    """Dict-form override + revalidate (same path as scenario overlays)."""
    from port_twin.config.overlay import apply_overrides

    merged = apply_overrides(cfg.model_dump(), {path: value})
    merged.pop("_overlay_warnings", None)
    return SimConfig.model_validate(merged)


def _eval(cfg: SimConfig, kpi: str, reps: int, out_dir: str, scenario: str) -> tuple[float, float]:
    """(mean, t-CI half-width) of ``kpi`` over ``reps`` replications."""
    from port_twin.experiments.replications import run_replications

    df = run_replications(cfg, reps, out_dir=out_dir, scenario_name=scenario)
    values = pd.to_numeric(df[kpi], errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values):
        return float("nan"), float("nan")
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, float("nan")
    from scipy import stats

    t_crit = float(stats.t.ppf(0.5 + 0.95 / 2.0, len(values) - 1))
    return mean, float(t_crit * np.std(values, ddof=1) / np.sqrt(len(values)))


def stress_test(base_cfg, kpi: str, threshold: float, lo: float = 0.5, hi: float = 3.0, reps: int = 10,
                tol: float = 0.02) -> dict:
    """Bisection on ``demand.volume_scale`` for the smallest scale where mean KPI (CI-aware) crosses threshold.
    Return {breaking_scale, kpi_at_break, evaluations}. Monotonicity assumed and checked on endpoints.

    CI-aware: a scale counts as crossed when ``mean`` and ``mean + ci`` (in the crossing direction)
    are both on the crossing side of ``threshold``; a CI straddling the threshold keeps the search
    moving toward the smaller scale. ``breaking_scale`` is the smallest evaluated scale still known
    NOT to cross (the bisection bracket's safe side).
    """
    out_dir = os.path.join("runs", "stress")
    evaluations = 0
    lo_mean, lo_ci = _eval(base_cfg, kpi, reps, out_dir, f"stress_lo_{lo:.4f}")
    hi_mean, _ = _eval(_apply_override(base_cfg, "demand.volume_scale", hi), kpi, reps,
                       out_dir, f"stress_hi_{hi:.4f}")
    evaluations += 2
    direction = np.sign(hi_mean - lo_mean)
    if direction == 0 or not np.isfinite(direction):
        raise ValueError(f"stress_test: '{kpi}' is non-monotonic in demand.volume_scale on [{lo}, {hi}]")

    def crossed(mean: float, ci: float) -> bool:
        if not np.isfinite(mean):
            return False
        edge = mean + direction * (ci if np.isfinite(ci) else 0.0)
        return (mean - threshold) * direction >= 0 and (edge - threshold) * direction >= 0

    if crossed(lo_mean, lo_ci):  # even the safe endpoint crosses -> report it
        return {"breaking_scale": lo, "kpi_at_break": lo_mean, "evaluations": evaluations}
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        mid_mean, mid_ci = _eval(_apply_override(base_cfg, "demand.volume_scale", mid), kpi, reps,
                                 out_dir, f"stress_mid_{mid:.4f}")
        evaluations += 1
        if crossed(mid_mean, mid_ci):
            hi = mid
        else:
            lo, lo_mean, lo_ci = mid, mid_mean, mid_ci
    return {"breaking_scale": lo, "kpi_at_break": lo_mean, "evaluations": evaluations}


def break_even_search(base_cfg, param_path: str, kpi: str, target: float, lo: int, hi: int,
                      reps: int = 20) -> dict:
    """Smallest integer value of ``param_path`` (e.g. cranes, berths) meeting ``kpi <= target`` (or >=), with CI;
    linear scan from lo for small ranges else bisection.

    Direction is inferred from the endpoints: if the KPI decreases with the parameter, the criterion is
    ``kpi <= target``; if it increases, ``kpi >= target``. Returns
    {value, kpi_at_value, ci_half, direction, evaluations}; ``value = None`` when no integer in
    [lo, hi] meets the criterion.
    """
    out_dir = os.path.join("runs", "breakeven")
    lo_mean, _ = _eval(base_cfg, kpi, reps, out_dir, f"be_lo_{lo}")
    hi_mean, _ = _eval(_apply_override(base_cfg, param_path, hi), kpi, reps, out_dir, f"be_hi_{hi}")
    evaluations = 2
    direction = np.sign(hi_mean - lo_mean)
    if direction == 0 or not np.isfinite(direction):
        raise ValueError(f"break_even_search: '{kpi}' does not change with {param_path} on [{lo}, {hi}]")

    def meets(mean: float) -> bool:
        return (mean - target) * direction >= 0  # <= target when decreasing, >= when increasing

    if hi - lo <= 8:  # linear scan from lo for small ranges
        value, mean, ci = None, float("nan"), float("nan")
        for v in range(int(lo), int(hi) + 1):
            cfg = base_cfg if v == int(lo) else _apply_override(base_cfg, param_path, v)
            mean, ci = _eval(cfg, kpi, reps, out_dir, f"be_{v}")
            evaluations += 1
            if meets(mean):
                value = v
                break
        return {"value": value, "kpi_at_value": mean, "ci_half": ci,
                "direction": "decreasing" if direction < 0 else "increasing",
                "evaluations": evaluations}
    # bisection on the integer bracket [lo, hi]
    lo_i, hi_i = int(lo), int(hi)
    while lo_i < hi_i:
        mid = (lo_i + hi_i) // 2
        mean, ci = _eval(_apply_override(base_cfg, param_path, mid), kpi, reps, out_dir, f"be_{mid}")
        evaluations += 1
        if meets(mean):
            hi_i = mid
        else:
            lo_i = mid + 1
    mean, ci = _eval(_apply_override(base_cfg, param_path, lo_i), kpi, reps, out_dir, f"be_{lo_i}")
    evaluations += 1
    return {"value": lo_i if meets(mean) else None, "kpi_at_value": mean, "ci_half": ci,
            "direction": "decreasing" if direction < 0 else "increasing", "evaluations": evaluations}


def monte_carlo_risk(base_cfg, event_templates: list, n_runs: int, kpi: str) -> pd.DataFrame:
    """Draw probabilistic disruption timelines (event.probability, start/duration distributions) per run;
    return KPI distribution, VaR95/CVaR95 of loss.

    ``event_templates``: EventCfg instances or dicts. Per run, an event fires with probability
    ``probability``; when it fires, ``start_h``/``duration`` are drawn from their (possibly constant)
    specs via the analysis stream ``StreamFactory(seed, replication=run).stream('monte_carlo_risk')``
    (the in-sim randomness stays untouched => CRN preserved). Loss := ``total_cost`` of the run
    (costs are the loss; margin = revenue - cost). Returns a per-run frame [run, kpi, loss] with
    ``var95``/``cvar95`` attached in ``df.attrs``.
    """
    from port_twin.distributions.factory import build_distribution
    from port_twin.experiments.runner import run_once
    from port_twin.rng.streams import StreamFactory

    rows: list[dict] = []
    for run in range(int(n_runs)):
        rng = StreamFactory(base_cfg.run.seed, replication=run).stream("monte_carlo_risk")
        events: list[EventCfg] = []
        for tpl in event_templates:
            event = EventCfg.model_validate(tpl) if isinstance(tpl, dict) else tpl
            if float(rng.random()) >= event.probability:
                continue
            start = build_distribution(event.start_h).sample(rng)
            duration = build_distribution(event.duration).sample(rng)
            events.append(event.model_copy(update={"start_h": start, "duration": duration}))
        cfg = SimConfig.model_validate({**base_cfg.model_dump(), "events": [e.model_dump() for e in events]})
        result = run_once(cfg, replication=run, out_dir=None, scenario_name="mc_risk")
        rows.append({"run": run, "kpi": float(result.kpis.get(kpi, float("nan"))),
                     "loss": float(result.costs.get("total_cost", float("nan")))})
    df = pd.DataFrame(rows)
    losses = pd.to_numeric(df["loss"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(losses):
        var95 = float(np.percentile(losses, 95))
        tail = losses[losses >= var95]
        df.attrs["var95"] = var95
        df.attrs["cvar95"] = float(np.mean(tail)) if len(tail) else var95
    else:
        df.attrs["var95"] = df.attrs["cvar95"] = float("nan")
    return df