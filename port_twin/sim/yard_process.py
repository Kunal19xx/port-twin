"""Yard handling. A-09."""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import simpy

if TYPE_CHECKING:
    from port_twin.entities.container import Container
    from port_twin.sim.context import SimContext


def _acquire_block(ctx: SimContext, container: Container):
    """Yield (block, ) once a block can accept the container; emit 'yard_blocked' + wait for space otherwise.

    The block choice comes from ``policies.yard``; while no block is feasible the container waits on a
    yard-space event (no polling) and a 'yard_blocked' event is emitted at the nearest infeasible block
    so the blocked time is visible to the KPIs.
    """
    while True:
        feasible = [b for b in ctx.yard_blocks.values() if b.can_accept(container)]
        if feasible:
            block_id = ctx.policies.yard.choose_block(container, list(ctx.yard_blocks.values()), ctx)
            return ctx.yard_blocks[block_id]
        # yard full: report the block nearest the gate that came closest, then sleep until space frees.
        nearest = min(ctx.yard_blocks.values(),
                      key=lambda b: (b.spec.dist_gate_m, b.block_id)) if ctx.yard_blocks else None
        if nearest is not None:
            ctx.emit("yard_blocked", block_id=nearest.block_id, containers=1,
                     entity_type="yard", entity_id=nearest.block_id)
        yield ctx.wait_for_yard_space()


def _lift_with_rtg(ctx: SimContext, block: Any, container: Container, rehandle: bool) -> Generator:
    """Acquire an RTG from the block pool, perform rehandles + the lift, return the RTG.

    Rehandles are emitted as 'rehandle' events (container_id, block_id) before the container lands;
    the RTG move time already covers them via ``YardCrane.move_duration_h(rehandles=...)``.
    """
    env = ctx.env
    from port_twin.resources.stateful import _StateInterrupt

    rtg = yield block.rtg_pool.get()
    res = rtg.resource
    try:
        while True:
            yield res.when_available()
            try:
                with res.request() as admitted:
                    yield admitted
                    rtg.set_activity(ctx, "working")  # tracked interval => RTG utilisation KPI
                    rng = ctx.rng(f"yard.rtg_lift.{container.container_id}")
                    n_reh = block.expected_rehandles(container, rng) if rehandle else 0
                    for _ in range(n_reh):
                        ctx.emit("rehandle", container_id=container.container_id,
                                 block_id=block.block_id, entity_type="yard",
                                 entity_id=block.block_id)
                    dur = rtg.move_duration_h(ctx.rng(f"yard.rtg.{rtg.equipment_id}"), ctx, n_reh)
                    yield env.timeout(dur)
                    rtg.set_activity(ctx, "idle")
                break
            except _StateInterrupt:  # capacity lost mid-lift (weather/breakdown): A-19 retry
                rtg.set_activity(ctx, "blocked", reason="event")
                continue
    finally:
        rtg.set_activity(ctx, "idle")
        block.rtg_pool.put(rtg)


def receive_container(ctx: SimContext, container: Container, source: str) -> Generator[simpy.Event, Any, None]:
    """source in {quay, gate, rail}. Choose block (``policies.yard``); full => emit 'yard_blocked' and wait
    on space event; RTG from block pool (+operator); lift with rehandles; allocate slot; emit 'yard_in'."""
    if source not in ("quay", "gate", "rail"):
        msg = f"yard receive source must be quay/gate/rail, got '{source}'"
        raise ValueError(msg)
    env = ctx.env
    block = yield from _acquire_block(ctx, container)
    # entity transitions: a box discharged from a vessel reaches the lift via quay/itv (legal table);
    # gate/rail boxes are handed over directly.
    if container.location == "vessel":
        container.move_to("quay", ctx.now())
    if container.location == "quay":
        container.move_to("itv", ctx.now())
    yield from _lift_with_rtg(ctx, block, container, rehandle=True)
    # race guard: a concurrent receiver may have taken the last space while this lift was running.
    while not block.can_accept(container):
        block = yield from _acquire_block(ctx, container)
    block.allocate(container)
    container.move_to("yard", ctx.now())
    ctx.emit("yard_in", container_id=container.container_id, block_id=block.block_id,
             teu=container.teu, capacity_teu=float(block.spec.capacity_teu),
             entity_type="container", entity_id=container.container_id)
    ctx.notify_container_yard(container.container_id)


def retrieve_container(ctx: SimContext, container: Container, destination: str) -> Generator[simpy.Event, Any, None]:
    """Wait customs release (and customs system availability); RTG; lift with rehandles (emit 'rehandle');
    release slot; emit 'yard_out'; return when handed to ITV/truck/train."""
    env = ctx.env
    rec = container.record
    # customs release (A-18): the customs *system* outage degrades this only in Phase 5 (no system
    # entities yet); the release timestamp itself is demand data.
    if rec.customs_hold and ctx.now() < float(rec.hold_release_h):
        yield env.timeout(float(rec.hold_release_h) - ctx.now())
    block = ctx.yard_blocks.get(str(container.block_id))
    if block is None:
        msg = f"container {container.container_id} is not allocated to a yard block"
        raise RuntimeError(msg)
    yield from _lift_with_rtg(ctx, block, container, rehandle=True)
    block.release(container)
    ctx.emit("yard_out", container_id=container.container_id, block_id=block.block_id,
             teu=container.teu, entity_type="container", entity_id=container.container_id)
    ctx.notify_yard_space()
    # hand-over to the next node (legal-transition table on the container entity).
    if destination in ("gate", "train"):
        container.move_to(destination, ctx.now())
    elif destination == "itv":
        container.move_to("itv", ctx.now())
    elif destination == "quay":
        container.move_to("itv", ctx.now())
        container.move_to("quay", ctx.now())
    else:
        msg = f"unknown yard destination '{destination}'"
        raise ValueError(msg)