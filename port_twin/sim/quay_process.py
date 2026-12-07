"""Quay work. Gist §6 Quay; A-05."""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import simpy

if TYPE_CHECKING:
    from port_twin.entities.crane import QuayCrane
    from port_twin.entities.vessel import Vessel
    from port_twin.sim.context import SimContext


def work_vessel(ctx: SimContext, vessel: Vessel,
                  cranes: list[QuayCrane]) -> Generator[simpy.Event, Any, None]:
    """Split discharge/load among cranes and run one ``crane_worker`` each.

    Sequential or dual-cycle per ``service.dual_cycle``; remaining work is reassigned if a crane goes
    DOWN or is added; finishes when both counters reach 0. The vessel process emits 'service_start'
    (berth admission) and 'service_end' (after unberthing); this module only runs the workers.

    Phase 3 slice: moves are drawn from the vessel's move counters (no container/ITV process yet), cranes
    work sequentially (discharge first), and reassignment happens implicitly - a DOWN crane's worker retries
    on ``when_available``, so remaining work is absorbed by the cranes still running.
    """
    env = ctx.env

    active = [0]
    done_evt = env.event()

    def counted_worker(crane: QuayCrane) -> Generator[simpy.Event, Any, None]:
        """Run one crane worker; signal completion when the last one exits."""
        try:
            yield from crane_worker(ctx, crane, vessel)
        finally:
            active[0] -= 1
            if active[0] == 0 and not done_evt.triggered:
                done_evt.succeed()

    for crane in sorted(cranes, key=lambda c: c.spec.equipment_id):
        active[0] += 1
        env.process(counted_worker(crane))

    yield done_evt
    done = ctx.service_done.get(vessel.vessel_id)
    if done is not None:
        done.succeed()


def crane_worker(ctx: SimContext, crane: QuayCrane, vessel: Vessel) -> Generator[simpy.Event, Any, None]:
    """Perform one move per loop iteration.

    Per move: wait ``when_available`` (blocked_reason set by constraint cause) -> labor operator
    (``labor.acquire('qc_operator')``) -> ITV/container ready (else blocked 'no_itv'/'no_container')
    -> preemptible timeout ``crane.move_duration_h`` (resume remaining on preempt, A-19) -> update
    counters, emit 'qc_move' (gross; net excludes delays). Never two containers at once.

    Phase 3 slice: quay container stock is unlimited (no ITV process yet), so the 'no_itv'/'no_container'
    branches never trigger; preemption is handled by retrying the request after ``_StateInterrupt``.
    """
    env = ctx.env
    rng = ctx.rng(f"quay.{crane.spec.equipment_id}")
    from port_twin.entities.equipment import QuayCrane as EquipmentQuayCrane
    from port_twin.resources.stateful import _StateInterrupt

    assert isinstance(crane, EquipmentQuayCrane)  # engine builds entities.equipment cranes
    res = crane.resource
    crane.set_activity(ctx, "working")  # one interval for the whole service window (no idle flicker)
    while vessel.remaining_discharge + vessel.remaining_load > 0 and vessel.status == "working":
        yield res.when_available()
        try:
            with res.request() as admitted:
                yield admitted
                dur = crane.move_duration_h(rng, ctx)
                yield env.timeout(dur)
        except _StateInterrupt:  # capacity lost mid-move (weather/breakdown): A-19 retry
            crane.set_activity(ctx, "blocked", reason="event")
            continue  # move not counted; re-request from scratch
        # perform the move: discharge first, then load (dual-cycle would pair them; Phase 4)
        if vessel.remaining_discharge > 0:
            vessel.remaining_discharge -= 1
            move_type = "discharge"
        else:
            vessel.remaining_load -= 1
            move_type = "load"
        crane.moves_done += 1
        crane.busy_time_h += dur
        ctx.emit("qc_move", crane_id=crane.equipment_id, vessel_id=vessel.vessel_id,
                 container_id=f"{vessel.vessel_id}-{move_type[0].upper()}{crane.moves_done}",
                 move_type=move_type, teu=2)
    crane.set_activity(ctx, "idle")