"""Optimisation-based policies (Phase 8, optional; interface identical to heuristics)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from port_twin.policies.base import BerthAllocationPolicy, BerthDecision

if TYPE_CHECKING:
    from port_twin.entities.berth import Berth
    from port_twin.entities.vessel import Vessel
    from port_twin.sim.context import SimContext


class MIPBerthPolicy(BerthAllocationPolicy):
    """Rolling-horizon berth allocation minimising weighted waiting (OR-tools CP-SAT).

    name='mip_berth'. params: horizon_h, reoptimize_every_h, time_limit_s. Deterministic given seed.
    """

    def decide(self, vessel: Vessel, waiting: list[Vessel], berths: list[Berth],
               ctx: SimContext) -> BerthDecision:
        """Rolling-horizon decision (Phase 8)."""
        raise NotImplementedError("MIPBerthPolicy.decide")
