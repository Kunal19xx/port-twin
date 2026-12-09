"""Stochastic breakdowns and planned maintenance. A-15, A-19."""
from __future__ import annotations

import math
from collections.abc import Generator
from typing import Any

import numpy as np

from port_twin.distributions.factory import build_distribution
from port_twin.resources.stateful import Constraint


def _sample_h(qty: Any, rng: np.random.Generator) -> float:
    """Resolve a ``float | DistSpec`` quantity to hours."""
    if isinstance(qty, (int, float)):
        return float(qty)
    return float(build_distribution(qty).sample(rng))


def _resource_type(res: Any) -> str:
    """Uppercase reliability key ('QC'/'RTG'/'ITV'/'RS') from a StatefulResource kind tag."""
    return str(res.kind).upper()


def breakdown_process(ctx, resource_id: str) -> Generator[Any, Any, Any]:
    """TTF ~ reliability.by_type[type].mtbf_h (operating clock = only counts time spent working, or calendar,
    per ``clock``), stream ``failure.<id>``; add Constraint('breakdown:<id>', cause='breakdown', cf=0); repair ~
    mttr_h (+ spare_parts_delay_h); remove; emit 'breakdown_start/end'. Ageing: mtbf scaled by
    (1 - aging_factor_per_year*age)."""
    env = ctx.env
    res = ctx.registry.resolve(resource_id)[0]
    rel = ctx.cfg.reliability
    rtype = _resource_type(res)
    params = rel.by_type.get(rtype)
    if params is None:
        return  # no reliability model for this type: never fails
    rng = ctx.rng(f"failure.{resource_id}")
    age_h = 0.0
    while True:
        # TTF (exponential family via mtbf_h; ageing shortens it with calendar age in years)
        age_years = age_h / 8760.0
        mtbf = _sample_h(params.mtbf_h, rng) * max(0.05, 1.0 - params.aging_factor_per_year * age_years)
        wait = float(rng.exponential(mtbf))
        if params.clock == "operating":
            # operating clock: wait burns down only while the resource is 'working' (StateTracker).
            # Calendar time advances at least as fast as the operating clock, so a drawn TTF that
            # already exceeds the remaining horizon can never fire (and no later i.i.d. cycle can
            # either) - skip the hourly burn-down instead of scanning to the horizon. No events or
            # shared state are touched by the burn-down loop, so this never changes the event log.
            if wait >= ctx.cfg.run.horizon_h - ctx.now():
                return
            remaining = wait
            while remaining > 1e-9:
                yield env.timeout(min(remaining, 1.0))
                remaining -= _working_hours(ctx, resource_id, 1.0)
            age_h += wait
        else:
            yield env.timeout(wait)
            age_h += wait
        # repair
        mttr = _sample_h(params.mttr_h, rng) + _sample_h(rel.spare_parts_delay_h, rng)
        source = f"breakdown:{resource_id}"
        # emit BEFORE the constraint (the resource_capacity invariant compares down-events vs the
        # last resource_state capacity, which is still the pre-breakdown value at this point).
        ctx.emit("breakdown_start", resource_id=resource_id, entity_type="resource", entity_id=resource_id)
        res.add_constraint(Constraint(source=source, cause="breakdown", capacity_factor=0.0))
        yield env.timeout(mttr)
        res.remove_constraint(source)
        ctx.emit("breakdown_end", resource_id=resource_id, mttr_h=mttr,
                 entity_type="resource", entity_id=resource_id)


def _working_hours(ctx, resource_id: str, lookback_h: float) -> float:
    """Hours the resource spent in state 'working' within the last ``lookback_h`` (operating clock).

    Reads the tracker's raw per-entity list (not ``intervals()``) - the DataFrame rebuild would be
    far too expensive inside an hourly loop x 60+ resources.
    """
    now = ctx.now()
    ivs = getattr(ctx.tracker, "_intervals", {}).get(resource_id, [])
    lo = now - lookback_h
    total = 0.0
    for t0, t1, state, _reason, _cause in ivs:
        if state != "working":
            continue
        a, b = max(t0, lo), min(t1, now)
        if b > a:
            total += b - a
    return min(total, lookback_h)


def common_cause_process(ctx, cc) -> Generator[Any, Any, Any]:
    """Poisson(rate_per_h) events grounding ``fraction_affected`` of an equipment type simultaneously."""
    from port_twin.disruptions.effects import RemoveCapacityEffect

    env = ctx.env
    rng = ctx.rng(f"common_cause.{cc.equipment_type}")
    effect = RemoveCapacityEffect()
    k = 0
    while True:
        gap = float(rng.exponential(1.0 / cc.rate_per_h)) if cc.rate_per_h > 0 else math.inf
        yield env.timeout(gap)
        k += 1
        targets = [res for res in ctx.registry.all().values()
                   if _resource_type(res) == cc.equipment_type.upper()]
        if not targets:
            continue
        units = max(1, int(round(cc.fraction_affected * len(targets))))
        duration = _sample_h(cc.duration_h, rng)
        source = f"common_cause:{cc.equipment_type}:{k}"
        effect.apply(ctx, source, targets, units=units,
                     params=None)
        ctx.emit("disruption_start", event_id=source, target=cc.equipment_type,
                 entity_type="resource", entity_id=cc.equipment_type)
        yield env.timeout(duration)
        effect.revert(ctx, source, targets, ramp_h=0.0)
        ctx.emit("disruption_end", event_id=source, target=cc.equipment_type,
                 entity_type="resource", entity_id=cc.equipment_type)


def maintenance_process(ctx, resource_id: str) -> Generator[Any, Any, Any]:
    """Delegates timing to ``policies.maintenance`` (preventive/corrective/predictive); applies
    Constraint('maintenance', cause='maintenance'); emits 'maintenance_start/end'."""
    env = ctx.env
    res = ctx.registry.resolve(resource_id)[0]
    rtype = _resource_type(res)
    params = ctx.cfg.reliability.by_type.get(rtype)
    if params is None or not params.maintenance_interval_h:
        return  # no preventive maintenance modelled for this type
    interval = float(params.maintenance_interval_h)
    duration = float(params.maintenance_duration_h)
    if duration <= 0:
        return
    next_due = ctx.policies.maintenance.next_maintenance(res, ctx)
    if next_due is None:
        next_due = interval
    while True:
        yield env.timeout(max(0.0, float(next_due) - ctx.now()))
        source = f"maintenance:{resource_id}"
        ctx.emit("maintenance_start", resource_id=resource_id, entity_type="resource",
                 entity_id=resource_id)  # emit before the constraint (invariant ordering, see above)
        res.add_constraint(Constraint(source=source, cause="maintenance", capacity_factor=0.0))
        yield env.timeout(duration)
        res.remove_constraint(source)
        ctx.emit("maintenance_end", resource_id=resource_id, duration_h=duration,
                 entity_type="resource", entity_id=resource_id)
        next_due = ctx.policies.maintenance.next_maintenance(res, ctx)
        if next_due is None:
            return