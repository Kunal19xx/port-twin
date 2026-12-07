"""Equipment entities: QC, RTG, ITV, RS.

Activity (idle/working/blocked reason) is separate from availability (StatefulResource).
Idle-reason KPIs need ``blocked_reason`` in
{'no_itv','no_container','no_operator','weather','breakdown','maintenance','event'}.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from port_twin.data.schemas import EquipmentSpec
from port_twin.resources.stateful import StatefulResource

# kind / registry-group tags per equipment type (registry selector grammar).
_TAGS: dict[str, tuple[str, list[str]]] = {
    "QC": ("qc", ["berths"]),
    "RTG": ("rtg", ["yard"]),
    "ITV": ("itv", ["yard"]),
    "RS": ("rs", ["rail"]),
}


class _Equipment:
    """Common base: spec, resource (StatefulResource), activity, blocked_reason, busy_time_h, moves_done."""

    def __init__(self, spec: EquipmentSpec) -> None:
        self.spec = spec
        self.equipment_id = spec.equipment_id
        self.home = spec.home
        self.resource: StatefulResource | None = None
        self.activity = "idle"
        self.blocked_reason: str | None = None
        self.busy_time_h = 0.0
        self.moves_done = 0
        self.ctx: Any = None

    def attach(self, ctx: Any) -> None:
        """Create/register StatefulResource with tags (kind, group, id)."""
        self.ctx = ctx
        kind, groups = _TAGS[self.spec.type]
        self.resource = StatefulResource(
            ctx.env, self.equipment_id, kind, 1, [kind, *groups, self.equipment_id], ctx)

    def set_activity(self, ctx: Any, activity: str, reason: str | None = None) -> None:
        """Change activity and log a state interval via ctx.metrics.track_state."""
        self.activity = activity
        self.blocked_reason = reason
        tracker = getattr(ctx, "tracker", None) or getattr(ctx, "metrics", None)
        if tracker is not None:
            tracker.track_state(self.equipment_id, ctx.now(), activity, reason=reason or "")


class QuayCrane(_Equipment):
    """QC; ``berth_id`` assignment changes with crane policy."""

    def move_duration_h(self, rng: np.random.Generator, ctx: Any) -> float:
        """Sample ``service.quay_crane_move_time_min`` /60, divided by resource productivity."""
        from port_twin.distributions.factory import build_distribution

        spec = getattr(self, "_qc_move_dist", None)
        if spec is None:
            spec = self._qc_move_dist = build_distribution(ctx.cfg.service.quay_crane_move_time_min)
        dur = float(spec.sample(rng)) / 60.0
        if self.resource is not None:
            dur /= self.resource.productivity
        return dur


class YardCrane(_Equipment):
    """RTG attached to a block."""

    def move_duration_h(self, rng: np.random.Generator, ctx: Any, rehandles: int = 0) -> float:
        """Lift time x (1 + rehandles)."""
        from port_twin.distributions.factory import build_distribution

        dist = getattr(self, "_rtg_dist", None)
        if dist is None:
            dist = self._rtg_dist = build_distribution(ctx.cfg.service.rtg_move_time_min)
        return float(dist.sample(rng)) / 60.0 * (1 + rehandles)


class ReachStacker(_Equipment):
    """Rail yard / empties handler."""

    def move_duration_h(self, rng: np.random.Generator, ctx: Any) -> float:
        """Sample ``service.reach_stacker_move_time_min`` /60."""
        from port_twin.distributions.factory import build_distribution

        dist = getattr(self, "_rs_dist", None)
        if dist is None:
            dist = self._rs_dist = build_distribution(ctx.cfg.service.reach_stacker_move_time_min)
        return float(dist.sample(rng)) / 60.0


class TerminalTruck(_Equipment):
    """ITV (A-10). location: node id; km_driven."""

    def __init__(self, spec: EquipmentSpec) -> None:
        """ITV additionally tracks ``location`` (node id) and ``km_driven``."""
        super().__init__(spec)
        self.location: str | None = None
        self.km_driven = 0.0

    def travel_time_h(self, distance_m: float, rng: np.random.Generator, ctx: Any) -> float:
        """Distance / sampled speed; slowed by itv_slow_factor under poor visibility."""
        from port_twin.distributions.factory import build_distribution

        speed = getattr(self, "_speed_dist", None)
        if speed is None:
            speed = self._speed_dist = build_distribution(ctx.cfg.service.itv_speed_m_per_min)
        mean_h = distance_m / (float(speed.sample(rng)) * 60.0)
        dur = mean_h
        vis = float(getattr(ctx, "visibility_km", float("inf")))
        if vis < ctx.cfg.environment.itv_slow_visibility_km:
            dur /= ctx.cfg.environment.itv_slow_factor
        if self.resource is not None:
            dur /= self.resource.productivity
        self.km_driven += distance_m / 1000.0
        return dur