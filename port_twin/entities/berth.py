"""Berth entity."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from port_twin.data.schemas import BerthSpec
from port_twin.resources.stateful import AvailState

if TYPE_CHECKING:
    from port_twin.entities.vessel import Vessel


def tide_h(amplitude_m: float, period_h: float, phase_h: float, now_h: float) -> float:
    """Deterministic sinusoid component of tide height (m) at ``now_h``.

    A-07; surge noise is added by the environment process, not here.
    """
    if amplitude_m == 0.0 or period_h <= 0:
        return 0.0
    return amplitude_m * math.sin(2.0 * math.pi * (now_h - phase_h) / period_h)


class Berth:
    """Quay segment hosting <=1 vessel (A-06).

    Attributes: spec, resource (StatefulResource, cap 1), current_vessel, busy_time_h.
    """

    def __init__(self, spec: BerthSpec) -> None:
        """Store spec; SimPy objects created in ``attach``."""
        self.spec = spec
        self.resource: Any = None
        self.current_vessel: Vessel | None = None
        self.busy_time_h = 0.0
        self.ctx: Any = None

    def attach(self, ctx: Any) -> None:
        """Create/register the StatefulResource (tags: 'berth', 'berths', id)."""
        from port_twin.resources.stateful import StatefulResource

        self.ctx = ctx
        self.resource = StatefulResource(
            ctx.env, self.spec.berth_id, "berth", 1, ["berth", "berths", self.spec.berth_id], ctx)

    def can_host(self, vessel: Any, now_h: float) -> bool:
        """LOA <= length; draft + UKC <= depth + tide(now) (A-07); resource available and unoccupied."""
        if self.current_vessel is not None:
            return False
        if self.resource is not None and self.resource.state == AvailState.DOWN:
            return False
        tide_cfg = None
        if self.ctx is not None and self.ctx.cfg is not None:
            tide_cfg = self.ctx.cfg.environment.tide
        tide = tide_h(tide_cfg.amplitude_m, tide_cfg.period_h, tide_cfg.phase_h, now_h) if tide_cfg else 0.0
        ukc = tide_cfg.under_keel_clearance_m if tide_cfg else 0.0
        # 1e-9 m tolerance: tide-window solvers land exactly on the crossing where float error can
        # leave the comparison a few ULPs short of equality.
        return bool(vessel.loa_m <= self.spec.length_m
                    and vessel.draft_m + ukc <= self.spec.depth_m + tide + 1e-9)