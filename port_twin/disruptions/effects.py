"""The five primitive effects (gist §4.4): close, degrade, slow_down, remove_capacity, add_demand."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any

_CAUSES = {"breakdown", "maintenance", "weather", "labor", "system"}


def _cause_of(source: str) -> str:
    """Cause category for downtime-by-cause KPIs from the source tag ('<category>:<id>')."""
    prefix = source.split(":", 1)[0]
    return prefix if prefix in _CAUSES else "event"


class StopInjection(Exception):
    """Internal: cancels an injected (event-demand) vessel clone before it arrives."""


class Effect(ABC):
    """Reversible action on resolved targets, implemented via ``StatefulResource`` constraints."""

    @abstractmethod
    def apply(self, ctx, source: str, targets: list, factor: float = 1.0, units: int = 0,
              params: dict | None = None, window: tuple[float, float] | None = None) -> None:
        """Add constraint(s) tagged ``source`` (cause label from event type) to every target."""

    @abstractmethod
    def revert(self, ctx, source: str, targets: list, ramp_h: float = 0.0) -> None:
        """Remove constraint(s), optionally ramping back over ``ramp_h`` (recovery_ramp_h)."""


class CloseEffect(Effect):
    """capacity_factor=0 (DOWN)."""

    def apply(self, ctx, source: str, targets: list, factor: float = 1.0, units: int = 0,
              params: dict | None = None, window: tuple[float, float] | None = None) -> None:
        from port_twin.resources.stateful import Constraint

        for res in targets:
            res.add_constraint(Constraint(source=source, cause=_cause_of(source), capacity_factor=0.0))

    def revert(self, ctx, source: str, targets: list, ramp_h: float = 0.0) -> None:
        for res in targets:
            res.set_ramp(source, 1.0, ramp_h)


class DegradeEffect(Effect):
    """capacity_factor=f in (0,1)."""

    def apply(self, ctx, source: str, targets: list, factor: float = 1.0, units: int = 0,
              params: dict | None = None, window: tuple[float, float] | None = None) -> None:
        from port_twin.resources.stateful import Constraint

        for res in targets:
            res.add_constraint(Constraint(source=source, cause=_cause_of(source),
                                          capacity_factor=float(factor)))

    def revert(self, ctx, source: str, targets: list, ramp_h: float = 0.0) -> None:
        for res in targets:
            res.set_ramp(source, 1.0, ramp_h)


class SlowDownEffect(Effect):
    """productivity_factor=f (go-slow, rain, fog)."""

    def apply(self, ctx, source: str, targets: list, factor: float = 1.0, units: int = 0,
              params: dict | None = None, window: tuple[float, float] | None = None) -> None:
        from port_twin.resources.stateful import Constraint

        for res in targets:
            res.add_constraint(Constraint(source=source, cause=_cause_of(source),
                                          productivity_factor=float(factor)))

    def revert(self, ctx, source: str, targets: list, ramp_h: float = 0.0) -> None:
        for res in targets:
            res.set_ramp(source, 1.0, ramp_h)


class RemoveCapacityEffect(Effect):
    """Remove ``units`` servers or fraction (strike, construction)."""

    def apply(self, ctx, source: str, targets: list, factor: float = 1.0, units: int = 0,
              params: dict | None = None, window: tuple[float, float] | None = None) -> None:
        from port_twin.resources.stateful import Constraint

        if units > 0:
            total = sum(max(1, res.base_capacity) for res in targets)
            factor = max(0.0, 1.0 - units / total)
        for res in targets:
            res.add_constraint(Constraint(source=source, cause=_cause_of(source),
                                          capacity_factor=float(factor)))

    def revert(self, ctx, source: str, targets: list, ramp_h: float = 0.0) -> None:
        for res in targets:
            res.set_ramp(source, 1.0, ramp_h)


class AddDemandEffect(Effect):
    """Inject extra vessels/containers (diverted competitor, surge) from dedicated stream
    ``demand.event.<name>`` so baseline demand draws are untouched (CRN)."""

    def __init__(self) -> None:
        self._pending: list[Any] = []
        self._stopped = False

    def apply(self, ctx, source: str, targets: list, factor: float = 1.0, units: int = 0,
              params: dict | None = None, window: tuple[float, float] | None = None) -> None:
        params = params or {}
        multiplier = float(params.get("volume_multiplier", 1.0))
        extra = max(0.0, multiplier - 1.0)
        if extra <= 0.0:
            return
        name = source.split(":", 1)[-1]
        if window is None:
            window = (0.0, float(ctx.cfg.run.horizon_h))
        span = max(1e-9, window[1] - window[0])
        for rec in ctx.data.vessels:
            if self._stopped:
                break
            # CRN-safe multiplicity: same thinning rule as volume_scale>1, own stream (A-21/A-28).
            u = ctx.rng(f"demand.event.{name}.volume.{rec.vessel_id}").random()
            full = int(extra)
            frac = extra - full
            copies = [f"{rec.vessel_id}~{c}" for c in range(full)]
            if u < frac:
                copies.append(f"{rec.vessel_id}~{full}")
            for new_id in copies:
                self._inject(ctx, rec, new_id, name, window[0], span)

    def _inject(self, ctx, rec: Any, new_id: str, name: str, win_start: float, span: float) -> None:
        """Clone one baseline vessel (+ its containers) with a fresh ETA inside the event window."""
        from port_twin.entities.container import Container
        from port_twin.entities.vessel import Vessel
        from port_twin.sim.vessel_process import vessel_lifecycle

        rng = ctx.rng(f"demand.event.{name}.{new_id}")
        offset = win_start + float(rng.uniform(0.0, span))
        new_rec = replace(rec, vessel_id=new_id,
                          scheduled_eta_h=float(rec.scheduled_eta_h) + offset,
                          actual_eta_h=float(rec.actual_eta_h) + offset,
                          scheduled_etd_h=float(rec.scheduled_etd_h) + offset)
        vessel = Vessel(new_rec)
        ctx.vessels[new_id] = vessel

        suffix = f"~{new_id.rsplit('~', 1)[-1]}"
        for c in ctx.data.containers:
            if str(c.vessel_id) != str(rec.vessel_id):
                continue
            new_c = replace(c, container_id=f"{c.container_id}{suffix}", vessel_id=new_id,
                            ready_h=float(c.ready_h) + offset, hold_release_h=float(c.hold_release_h) + offset,
                            train_id="")
            ent = Container(new_c)
            ctx.containers[new_c.container_id] = ent

        def guarded() -> Any:
            try:
                yield from vessel_lifecycle(ctx, vessel)
            except StopInjection:
                return  # cancelled before arrival (event reverted); nothing else to undo

        self._pending.append((ctx.env.process(guarded()), vessel))

    def revert(self, ctx, source: str, targets: list, ramp_h: float = 0.0) -> None:
        # stop future injections; vessels already working finish (in-progress tasks finish, A-19).
        self._stopped = True
        for proc, vessel in self._pending:
            if vessel.status != "scheduled":
                continue  # already arrived/working: in-progress tasks finish (A-19), berth must not deadlock
            try:
                proc.interrupt(StopInjection())
            except RuntimeError:
                pass  # process already finished or gone


def get_effect(action: str) -> Effect:
    """Registry lookup by ActionCfg.action."""
    table: dict[str, type] = {
        "close": CloseEffect,
        "degrade": DegradeEffect,
        "slow_down": SlowDownEffect,
        "remove_capacity": RemoveCapacityEffect,
        "add_demand": AddDemandEffect,
    }
    if action not in table:
        msg = f"unknown disruption action '{action}' (have {sorted(table)})"
        raise ValueError(msg)
    return table[action]()