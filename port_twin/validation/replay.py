"""Replay of a known disruption (e.g. a past storm). Gist §7."""
from __future__ import annotations

from typing import Any

import numpy as np


def replay_disruption(base_cfg, disruption: dict, history) -> dict:
    """Inject the historical event (start/duration/affects), run replications, compare impact KPIs
    (peak queue, recovery time, lost TEU) with observed; return pass/fail with diagnostics.

    ``disruption`` needs ``name``, ``start_h``, ``duration_h`` and either:
      * ``overrides``: {config path: value} applied on top of ``base_cfg`` before the event window
        (the event itself is injected as an ``events.append`` EventCfg with the given ``affects``
        and optional ``capacity_factor``/``productivity_factor``), or
      * a matching entry in ``history.known_disruptions`` (matched by ``name``) supplying those.
    Impact KPIs to check come from ``disruption["observed_kpis"]`` {kpi: observed} (or the matched
    history entry): each sim mean must satisfy ``within_tolerance`` (rel tol from
    ``history.tolerance.get(kpi, 0.15)``). Returns ``{pass, name, kpis: {kpi: result}, window}``.
    """
    from port_twin.config.overlay import apply_overrides
    from port_twin.config.schema import SimConfig
    from port_twin.experiments.runner import run_once
    from port_twin.validation.statistical import within_tolerance

    name = disruption.get("name")
    if name is None:
        raise ValueError("replay_disruption: 'name' is required")
    observed_ref = next((d for d in history.known_disruptions if d.get("name") == name), {})
    overrides = dict(disruption.get("overrides") or observed_ref.get("overrides") or {})
    observed = dict(disruption.get("observed_kpis") or observed_ref.get("observed_kpis") or {})
    if not observed:
        raise ValueError(f"replay '{name}': no observed_kpis to compare against")

    start_h = float(disruption.get("start_h", observed_ref.get("start_h", 0.0)))
    duration_h = float(disruption.get("duration_h", observed_ref.get("duration_h", 24.0)))
    event: dict[str, Any] = {"name": f"replay-{name}", "type": disruption.get("type", "port_closure"),
                             "start_h": start_h, "duration": duration_h,
                             "affects": list(disruption.get("affects") or observed_ref.get("affects") or [])}
    for key in ("capacity_factor", "productivity_factor", "recovery_ramp_h"):
        val = disruption.get(key, observed_ref.get(key))
        if val is not None:
            event[key] = float(val)
    merged = apply_overrides(base_cfg.model_dump(mode="python"), {**overrides, "events.append": event})
    cfg = SimConfig.model_validate(merged)

    base_dict = base_cfg.model_dump(mode="python")
    base_values: dict[str, list[float]] = {}
    n_reps = max(1, min(int(getattr(cfg.run, "replications", 3) or 3), 5))
    for rep in range(n_reps):  # CRN: same replication indices as the disrupted runs
        base_kpis = run_once(SimConfig.model_validate(apply_overrides(base_dict, {})), rep).kpis
        for kpi in observed:
            base_values.setdefault(kpi, []).append(float(base_kpis.get(kpi, np.nan)))

    results: dict[str, Any] = {}
    overall = True
    for kpi, obs in observed.items():
        values = np.asarray([v for v in base_values.get(kpi, []) if np.isfinite(v)], float)
        if not len(values):
            results[kpi] = {"pass": False, "reason": f"KPI '{kpi}' unavailable in sim outputs"}
            overall = False
            continue
        mean = float(values.mean())
        ci = _ci95(values)
        tol = float(history.tolerance.get(kpi, 0.15))
        wt = within_tolerance(mean, ci, float(obs), tol)
        results[kpi] = wt
        overall = overall and wt["pass"]
    results["pass"] = bool(overall)
    results["name"] = name
    results["window"] = {"start_h": start_h, "end_h": start_h + duration_h}
    return results


def _ci95(values: np.ndarray) -> tuple[float, float]:
    """95% CI of the mean via the t-distribution."""
    import math

    import scipy.stats as st

    n = len(values)
    if n < 2:
        return (float("nan"), float("nan"))
    mean = float(values.mean())
    half = float(st.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n))
    return (mean - half, mean + half)