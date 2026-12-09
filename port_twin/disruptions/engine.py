"""Disruption engine: scheduled events + stochastic failures through ONE interface. Gist §4.4."""
from __future__ import annotations

from collections.abc import Generator
from typing import Any

from port_twin.config.schema import ActionCfg, EventCfg, SimConfig
from port_twin.disruptions.effects import get_effect
from port_twin.disruptions.failures import (
    breakdown_process,
    common_cause_process,
    maintenance_process,
)
from port_twin.disruptions.templates import expand_event, load_templates
from port_twin.disruptions.weather import weather_process

# selector groups that are NOT resources (effects handle them specially or skip them)
_VIRTUAL_TARGETS = {"demand", "customs"}


class DisruptionEngine:
    """Owns every process that changes resource state."""

    def __init__(self, ctx) -> None:
        """Load templates, expand events, resolve selectors (fail fast)."""
        self.ctx = ctx
        self.templates = load_templates("configs/event_templates.yaml")
        self.plans: list[tuple[EventCfg, list[ActionCfg], list[list[Any]]]] = []
        for ev in ctx.cfg.events:
            actions = [self._with_system_fallback(a, ev, ctx) for a in expand_event(ev, self.templates)]
            resolved: list[list[Any]] = []
            for action in actions:
                if _is_virtual(action):
                    resolved.append([])  # demand/customs: no resource to constrain
                    continue
                resolved.append(ctx.registry.resolve(action.target))  # KeyError = config error, fail fast
            self.plans.append((ev, actions, resolved))

    def _with_system_fallback(self, action: ActionCfg, ev: EventCfg, ctx) -> ActionCfg:
        """A-18: a template-driven system outage degrades the resources its system serves to that
        system's ``fallback_factor``, applied as a *productivity* (rate) reduction (``slow_down``).
        Every QC/ITV has base_capacity 1, so a capacity factor would floor to 0 = full stop - a
        closure, not the "manual fallback at X%" a system (IT) outage means: the equipment still
        runs, it just runs slower on manual fallback.

        Robustness (fail fast, never silently drop intent):
        - an event with explicit ``actions`` is returned untouched (the author is in control);
        - non-rate actions (close/remove_capacity) keep their capacity/closure semantics;
        - an explicit ``productivity_factor`` on the event wins over the fallback;
        - a ``capacity_factor`` on a template-driven system outage is a misconfiguration - capacity
          is meaningless across a heterogeneous served set (it would floor the QCs/ITVs to 0 while
          only thinning the gate) - so raise rather than apply or drop it."""
        if ev.actions or action.action not in ("degrade", "slow_down"):
            return action
        if not _targets_system(action.target):
            return action
        if action.productivity_factor is not None:
            return action  # explicit rate override (template {pf}) wins
        if ev.capacity_factor is not None:
            raise ValueError(
                f"event '{ev.name}': a system outage degrades the *rate* of the resources its system "
                f"serves, not their capacity - a capacity factor on single-server resources (QC/ITV) "
                f"floors to 0 = closure. Set productivity_factor (or rely on the system's "
                f"fallback_factor); use close / port_closure for an actual closure.")
        rate = self._system_fallback(action.target, ctx)
        if rate is None:
            return action
        return action.model_copy(update={"action": "slow_down", "productivity_factor": float(rate)})

    @staticmethod
    def _system_fallback(target: str, ctx) -> float | None:
        """Min ``fallback_factor`` over every ``system:<id>`` referenced in ``target`` (None if none)."""
        factors: list[float] = []
        for part in target.split("|"):
            part = part.strip()
            if part.startswith("system:"):
                sys_id = part.split(":", 1)[1]
                factors += [float(s.fallback_factor)
                            for s in ctx.cfg.topology.systems if s.id == sys_id]
        return min(factors) if factors else None

    def start(self) -> None:
        """Register processes: scheduled events, breakdowns, maintenance, common-cause, weather, systems."""
        ctx = self.ctx
        for ev, _actions, _resolved in self.plans:
            horizon = float(ctx.cfg.run.horizon_h)
            for start_h in _start_times(ev, horizon):
                ctx.env.process(self.run_event(ev, start_h))
        # stochastic failures / maintenance / common cause over every registered equipment resource
        for res in ctx.registry.all().values():
            kind = str(res.kind).lower()
            if kind in ("qc", "rtg", "itv", "rs"):
                rid = res.resource_id
                ctx.env.process(breakdown_process(ctx, rid))
                ctx.env.process(maintenance_process(ctx, rid))
        for cc in ctx.cfg.reliability.common_cause:
            ctx.env.process(common_cause_process(ctx, cc))
        # weather (stochastic generation or replay) drives thresholds for everyone
        ctx.env.process(weather_process(ctx))

    def run_event(self, ev: EventCfg, start_h: float | None = None) -> Generator[Any, Any, Any]:
        """Generator (``start_h``: occurrence start for repeats; None = ``ev.start_h``):
        sample start/duration from stream ``event.<name>`` (probability gate for Monte Carlo);
        timeout to start; apply actions; emit 'disruption_start'; timeout duration; revert with ramp;
        emit 'disruption_end'. Overlapping events compose via the min/product rule (A-18)."""
        ctx = self.ctx
        env = ctx.env
        rng = ctx.rng(f"event.{ev.name}")
        if ev.probability < 1.0 and float(rng.random()) > ev.probability:
            return  # Monte Carlo risk analysis: this replication is unaffected
        plan = next(p for p in self.plans if p[0] is ev)
        t_start = float(ev.start_h) if start_h is None else float(start_h)
        duration = _duration_h(ev, rng)
        yield env.timeout(max(0.0, t_start - env.now))
        window = (env.now, env.now + duration)
        for (action, targets) in zip(plan[1], plan[2], strict=True):
            if _is_virtual(action):
                continue  # demand/customs handled inside their effect (add_demand) or not modelled
            effect = get_effect(action.action)
            effect.apply(ctx, f"event:{ev.name}", targets,
                         factor=float(action.capacity_factor if action.capacity_factor is not None
                                    else action.productivity_factor if action.productivity_factor is not None
                                    else 1.0),
                         units=int(action.units or 0),
                         params=dict(action.params), window=window)
        ctx.emit("disruption_start", event_id=ev.name, target="|".join(ev.affects),
                 entity_type="event", entity_id=ev.name)
        yield env.timeout(duration)
        for (action, targets) in zip(plan[1], plan[2], strict=True):
            if _is_virtual(action):
                continue
            effect = get_effect(action.action)
            effect.revert(ctx, f"event:{ev.name}", targets, ramp_h=float(ev.recovery_ramp_h))
        ctx.emit("disruption_end", event_id=ev.name, target="|".join(ev.affects),
                 entity_type="event", entity_id=ev.name)


def _is_virtual(action: ActionCfg) -> bool:
    """True for actions targeting a non-resource group (demand/customs)."""
    if action.action == "add_demand":
        return True
    return all(part.strip() in _VIRTUAL_TARGETS for part in action.target.split("|"))


def _targets_system(target: str) -> bool:
    """True if any union member of ``target`` is a 'system:<id>' selector."""
    return any(part.strip().startswith("system:") for part in target.split("|"))


def _duration_h(ev: EventCfg, rng: Any) -> float:
    """Event duration in hours: constant or sampled from its DistSpec (stream ``event.<name>.duration``)."""
    from port_twin.distributions.factory import build_distribution

    if isinstance(ev.duration, (int, float)):
        return float(ev.duration)
    return float(build_distribution(ev.duration).sample(rng))


def _start_times(ev: EventCfg, horizon: float) -> list[float]:
    """One start (no repeat) or the repeated starts every_h up to ``count`` (None = every_h until the
    horizon)."""
    if ev.repeat is None:
        return [float(ev.start_h)]
    every = float(ev.repeat.every_h)
    if every <= 0:
        return [float(ev.start_h)]
    if ev.repeat.count is not None:
        return [float(ev.start_h) + k * every for k in range(int(ev.repeat.count))]
    n = int(max(0.0, (horizon - float(ev.start_h))) // every)
    return [float(ev.start_h) + k * every for k in range(n + 1)]