"""Heuristic policies (registered). Optimisation-based ones live in policies/optimization.py."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from port_twin.entities.berth import Berth
from port_twin.entities.vessel import Vessel
from port_twin.policies.base import (
    BerthAllocationPolicy,
    BerthDecision,
    CraneAssignmentPolicy,
    DispatchPolicy,
    GateAppointmentPolicy,
    MaintenancePolicy,
    YardAllocationPolicy,
)
from port_twin.policies.registry import register_policy

if TYPE_CHECKING:
    from port_twin.entities.crane import QuayCrane
    from port_twin.sim.context import SimContext


@register_policy("berth_allocation", "fcfs")
class FCFSBerthPolicy(BerthAllocationPolicy):
    """Earliest-arrived waiting vessel gets the smallest feasible free berth (tie: lowest id). name='fcfs'."""

    def decide(self, vessel: Vessel, waiting: list[Vessel], berths: list[Berth],
               ctx: SimContext) -> BerthDecision:
        """First in the waiting order claims a feasible berth; others wait."""
        order = sorted(waiting, key=lambda v: (v.t_arrival or 0.0, v.vessel_id))
        if not order or order[0].vessel_id != vessel.vessel_id:
            return BerthDecision(None)  # not this vessel's turn (FCFS)
        now = ctx.now()
        for berth in sorted(berths, key=lambda b: (len(b.spec.berth_id), b.spec.berth_id)):
            if berth.current_vessel is None and berth.can_host(vessel, now):
                return BerthDecision(berth.spec.berth_id)
        return BerthDecision(None)  # no feasible berth yet


@register_policy("berth_allocation", "priority")
class PriorityBerthPolicy(BerthAllocationPolicy):
    """Order by (priority asc, arrival asc). name='priority'. params: max_overtake_h (anti-starvation)."""

    def __init__(self, max_overtake_h: float | None = None) -> None:
        """``max_overtake_h``: a waiting vessel may not be overtaken for longer than this (None = forever)."""
        self.max_overtake_h = max_overtake_h

    def decide(self, vessel: Vessel, waiting: list[Vessel], berths: list[Berth],
               ctx: SimContext) -> BerthDecision:
        """Head of the (priority, arrival) order takes a feasible berth; starved vessels jump the queue."""
        now = ctx.now()
        candidates = [v for v in waiting if v.t_arrival is not None]
        if not candidates:
            return BerthDecision(None)

        def rank(v: Vessel) -> tuple[float, float, str]:
            return (v.record.priority, v.t_arrival or 0.0, v.vessel_id)

        head = min(candidates, key=rank)
        if head.vessel_id != vessel.vessel_id:
            # anti-starvation: allow overtaking if head has waited beyond max_overtake_h
            if self.max_overtake_h is not None and (now - (head.t_arrival or 0.0)) <= self.max_overtake_h:
                return BerthDecision(None)
            # try a berth this vessel can use while respecting higher-priority heads elsewhere is out
            # of scope; the head keeps its claim unless starved.
            if self.max_overtake_h is None:
                return BerthDecision(None)
        for berth in sorted(berths, key=lambda b: (len(b.spec.berth_id), b.spec.berth_id)):
            if berth.current_vessel is None and berth.can_host(vessel, now):
                return BerthDecision(berth.spec.berth_id)
        return BerthDecision(None)


@register_policy("berth_allocation", "contract_window")
class ContractualWindowBerthPolicy(BerthAllocationPolicy):
    """Honour guaranteed berth windows for contract vessels, FCFS otherwise (name='contract_window').

    params: windows {vessel_class|vessel_id: [start_h, end_h]}.
    """

    def __init__(self, windows: dict[str, list[float]] | None = None) -> None:
        """Mapping vessel class or id -> [start_h, end_h] guaranteed window."""
        self.windows = windows or {}
        self._fcfs = FCFSBerthPolicy()

    def _window(self, vessel: Vessel) -> list[float] | None:
        return self.windows.get(vessel.vessel_id) or self.windows.get(vessel.record.vessel_class)

    def decide(self, vessel: Vessel, waiting: list[Vessel], berths: list[Berth],
               ctx: SimContext) -> BerthDecision:
        """Contract vessels get their window honoured; everybody else follows FCFS."""
        window = self._window(vessel)
        now = ctx.now()
        if window is not None:
            if now < window[0]:
                return BerthDecision(None)
            for berth in sorted(berths, key=lambda b: (len(b.spec.berth_id), b.spec.berth_id)):
                if berth.current_vessel is None and berth.can_host(vessel, now):
                    return BerthDecision(berth.spec.berth_id)
            return BerthDecision(None)
        return self._fcfs.decide(vessel, waiting, berths, ctx)


@register_policy("crane_assignment", "equal_split")
class EqualSplitCranePolicy(CraneAssignmentPolicy):
    """min(max_cranes, available) cranes, prefer those already at the berth. name='equal_split'."""

    def assign(self, vessel: Vessel, available_cranes: list[QuayCrane], ctx: SimContext) -> list[QuayCrane]:
        """Home-berth cranes first (stable by id), then the rest, up to the vessel limit."""
        limit = min(vessel.record.max_cranes, len(available_cranes))
        pool = sorted(available_cranes, key=lambda c: c.spec.equipment_id)
        at_berth = [c for c in pool if c.spec.home == vessel.berth_id]
        others = [c for c in pool if c.spec.home != vessel.berth_id]
        return (at_berth + others)[:limit]


@register_policy("crane_assignment", "productivity_target")
class ProductivityTargetCranePolicy(CraneAssignmentPolicy):
    """Smallest crane count meeting params.target_moves_per_ship_hour. name='productivity_target'."""

    def __init__(self, target_moves_per_ship_hour: float) -> None:
        """Target gross moves per ship-hour."""
        self.target_moves_per_ship_hour = target_moves_per_ship_hour

    def assign(self, vessel: Vessel, available_cranes: list[QuayCrane], ctx: SimContext) -> list[QuayCrane]:
        """Fewest cranes whose combined mean rate reaches the target, capped by availability."""
        spec = ctx.cfg.service.quay_crane_move_time_min
        mean_min = spec if isinstance(spec, float) else float(spec.mean or spec.value or 0.0)
        rate_per_crane = 60.0 / mean_min if mean_min > 0 else 0.0
        if rate_per_crane <= 0:
            n = min(vessel.record.max_cranes, len(available_cranes))
        else:
            n = min(vessel.record.max_cranes, len(available_cranes),
                    max(1, math.ceil(self.target_moves_per_ship_hour / rate_per_crane)))
        return sorted(available_cranes, key=lambda c: c.spec.equipment_id)[:n]


@register_policy("yard_allocation", "nearest_free_block")
class NearestFreeBlockPolicy(YardAllocationPolicy):
    """Nearest feasible block, avoiding over-target utilisation when alternatives exist.

    name='nearest_free_block'.
    """

    def __init__(self, target_utilization: float = 1.0) -> None:
        """Utilisation cap that is avoided when a feasible alternative exists."""
        self.target_utilization = target_utilization

    def choose_block(self, container: Any, blocks: list[Any], ctx: SimContext) -> str:
        """Nearest block that can accept; prefers blocks below the utilisation target."""
        feasible = [b for b in blocks if b.can_accept(container)]
        if not feasible:
            msg = f"no feasible yard block for {container.container_id}"
            raise RuntimeError(msg)

        def dist(b: Any) -> float:
            return ctx.data.distances.get((b.block_id, "gate"), 0.0)

        def frac(b: Any) -> float:
            return b.occupancy_teu / b.spec.capacity_teu if b.spec.capacity_teu else 1.0

        low = [b for b in feasible if frac(b) <= self.target_utilization]
        pool = low or feasible
        return str(min(pool, key=lambda b: (dist(b), b.block_id)).block_id)


@register_policy("yard_allocation", "segregate_vessel")
class SegregatedByVesselPolicy(YardAllocationPolicy):
    """Keep a vessel's exports together (reduces rehandles). name='segregate_vessel'."""

    def choose_block(self, container: Any, blocks: list[Any], ctx: SimContext) -> str:
        """Reuse the block already holding boxes of the same vessel, else nearest feasible."""
        for b in blocks:
            for cid, _slot in b.containers.items():
                rec = ctx.containers.get(cid)
                if rec is not None and getattr(rec.record, "vessel_id", None) == container.record.vessel_id:
                    if b.can_accept(container):
                        return str(b.block_id)
        return NearestFreeBlockPolicy().choose_block(container, blocks, ctx)


@register_policy("yard_allocation", "segregate_destination")
class SegregatedByDestinationPolicy(YardAllocationPolicy):
    """Group by inland mode/destination. name='segregate_destination'."""

    def choose_block(self, container: Any, blocks: list[Any], ctx: SimContext) -> str:
        """Reuse a block already holding the same inland mode, else nearest feasible."""
        mode = getattr(container.record, "inland_mode", "")
        for b in blocks:
            for cid, _slot in b.containers.items():
                rec = ctx.containers.get(cid)
                if rec is not None and getattr(rec.record, "inland_mode", "") == mode:
                    if b.can_accept(container):
                        return str(b.block_id)
        return NearestFreeBlockPolicy().choose_block(container, blocks, ctx)


@register_policy("dispatching", "nearest_idle")
class NearestIdleDispatchPolicy(DispatchPolicy):
    """Jobs by due time, matched to the nearest idle vehicle (name='nearest_idle').

    params: dedicated (bool) pooled vs dedicated.
    """

    def __init__(self, dedicated: bool = False) -> None:
        """``dedicated``: pooled (False) vs dedicated (True) vehicle assignment."""
        self.dedicated = dedicated

    def select(self, idle_vehicles: list[Any], pending_jobs: list[Any], ctx: SimContext) -> list[Any]:
        """Greedy: due-earliest job first, matched to its nearest idle vehicle."""
        pairs: list[Any] = []
        vehicles = list(idle_vehicles)
        for job in sorted(pending_jobs, key=lambda j: (j.get("due_h", 0.0), j.get("job_id", ""))):
            if not vehicles:
                break
            # Key each vehicle ONCE (min() would re-call the key per comparison): travel_time_h
            # consumes RNG and mutates km_driven, so identical call count + order => identical draws.
            keys = [(iv.travel_time_h(job["distance_m"], ctx.rng("policy.itv"), ctx),
                     iv.spec.equipment_id) for iv in vehicles]
            best = min(range(len(keys)), key=lambda i: keys[i])  # first-min ties, same as min()
            v = vehicles.pop(best)
            pairs.append((v, job))
        return pairs


@register_policy("dispatching", "due_date")
class DueDateDispatchPolicy(DispatchPolicy):
    """Earliest-due-date first, ties by distance. name='due_date'."""

    def select(self, idle_vehicles: list[Any], pending_jobs: list[Any], ctx: SimContext) -> list[Any]:
        """Greedy EDD: jobs by (due_h, distance), matched to the idle vehicle with the same id order."""
        pairs: list[Any] = []
        vehicles = sorted(idle_vehicles, key=lambda iv: iv.spec.equipment_id)
        for job in sorted(pending_jobs, key=lambda j: (j.get("due_h", 0.0), j.get("distance_m", 0.0))):
            if not vehicles:
                break
            pairs.append((vehicles.pop(0), job))
        return pairs


@register_policy("maintenance", "preventive")
class PreventiveMaintenancePolicy(MaintenancePolicy):
    """Fixed interval, start when idle (wait <= max_defer_h, then force). name='preventive'."""

    def __init__(self, max_defer_h: float = 12.0) -> None:
        """Maximum deferral before a maintenance is forced."""
        self.max_defer_h = max_defer_h

    def next_maintenance(self, resource: Any, ctx: SimContext) -> float | None:
        """Interval-based schedule anchored at sim start."""
        interval = getattr(ctx.cfg.reliability.by_type.get(getattr(resource, "kind", ""), None),
                           "maintenance_interval_h", None)
        if interval is None:
            return None
        last = getattr(resource, "last_maintenance_h", 0.0)
        return float(last) + float(interval)


@register_policy("maintenance", "corrective")
class CorrectiveOnlyMaintenancePolicy(MaintenancePolicy):
    """No planned maintenance: failures only, optionally aged failure rate (name='corrective')."""

    def next_maintenance(self, resource: Any, ctx: SimContext) -> float | None:
        """Never scheduled."""
        return None


@register_policy("maintenance", "predictive")
class PredictiveMaintenancePolicy(MaintenancePolicy):
    """Trigger before expected failure (name='predictive').

    Detection probability params.detect_prob, lead time params.lead_h.
    """

    def __init__(self, detect_prob: float = 0.0, lead_h: float = 0.0) -> None:
        """Detection probability and lead time before expected failure."""
        self.detect_prob = detect_prob
        self.lead_h = lead_h

    def next_maintenance(self, resource: Any, ctx: SimContext) -> float | None:
        """Phase 3 slice: predictive maintenance not modelled (failures only)."""
        return None


@register_policy("gate_appointment", "none")
class NoAppointmentPolicy(GateAppointmentPolicy):
    """Walk-in. name='none'."""

    def assign_slot(self, truck_request: Any, ctx: SimContext) -> float | None:
        """No appointment; walk-ins allowed."""
        return None


@register_policy("gate_appointment", "slots")
class SlotAppointmentPolicy(GateAppointmentPolicy):
    """Fixed slots of params.slot_h with params.slot_capacity trucks. name='slots'."""

    def __init__(self, slot_h: float = 1.0, slot_capacity: int = 1) -> None:
        """Slot length and trucks per slot."""
        self.slot_h = slot_h
        self.slot_capacity = slot_capacity
        self._used: dict[float, int] = {}

    def assign_slot(self, truck_request: Any, ctx: SimContext) -> float | None:
        """Next slot with remaining capacity (None if the horizon is full)."""
        requested = float(getattr(truck_request, "appointment_h", ctx.now()))
        start = math.floor(requested / self.slot_h) * self.slot_h
        while self._used.get(start, 0) >= self.slot_capacity:
            start += self.slot_h
        self._used[start] = self._used.get(start, 0) + 1
        return start