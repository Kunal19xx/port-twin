"""Rail. A-14."""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import simpy

from port_twin.entities.rail import Train

if TYPE_CHECKING:
    from port_twin.data.schemas import TrainVisit
    from port_twin.sim.context import SimContext


def _next_train_id(ctx: SimContext, arrival_h: float) -> str:
    """Id of the next train after ``arrival_h`` ('' when none: the box simply stays/rolls at horizon)."""
    later = sorted((t.train_id for t in ctx.data.trains if float(t.arrival_h) > arrival_h + 1e-9))
    return later[0] if later else ""


def rail_visits(ctx: SimContext) -> Generator[simpy.Event, Any, None]:
    """Spawn ``train_visit`` per train at arrival_h."""
    env = ctx.env
    for spec in sorted(ctx.data.trains, key=lambda t: (float(t.arrival_h), t.train_id)):
        t = float(spec.arrival_h)
        if t > ctx.now():
            yield env.timeout(t - ctx.now())
        env.process(train_visit(ctx, spec))


def train_visit(ctx: SimContext, spec: TrainVisit) -> Generator[simpy.Event, Any, None]:
    """Occupy a track; unload imports / load exports with reach stackers at ``rail_load_rate_teu_per_h``;
    depart at departure_h or when done (emit 'train_delay'); overflow beyond slot capacity => 'rail_rolled'."""
    env = ctx.env
    from port_twin.sim.yard_process import receive_container, retrieve_container

    train = Train(spec)
    train.t_arrival = ctx.now()
    ctx.emit("train_arrival", train_id=train.train_id, track=spec.track,
             entity_type="train", entity_id=train.train_id)
    # sticky: the track lock spans the whole train visit (like a berthed vessel's lock); a rail
    # closure blocks NEW trains, never preempts one mid-visit.
    with ctx.rail_tracks.request(sticky=True) as admitted:
        yield admitted
        # boxes of this train, deterministic order; exports arrive ON this train, imports were
        # discharged from the vessel into the yard and are picked up here.
        mine = [c for c in ctx.containers.values() if str(c.record.train_id) == train.train_id]
        exports = sorted((c for c in mine if c.record.flow == "export"), key=lambda c: c.container_id)
        imports = sorted((c for c in mine if c.record.flow == "import"), key=lambda c: c.container_id)
        next_id = _next_train_id(ctx, float(spec.arrival_h))
        rate = float(ctx.cfg.service.rail_load_rate_teu_per_h)  # TEU/h handling throughput cap
        cap = float(spec.slot_capacity_teu)
        loaded_teu = 0.0

        def _roll(cid: str) -> None:
            train.rolled.append(cid)
            ctx.emit("rail_rolled", container_id=cid, train_id=train.train_id, to_train_id=next_id,
                     entity_type="train", entity_id=train.train_id)

        # exports first: they arrive ON this train and are unloaded into the yard.
        for container in exports:
            if container.location != "train":  # never arrived on this train: roll it
                _roll(container.container_id)
                continue
            rs = _pick_rs(ctx)
            yield from _rs_move(ctx, rs, _handle_h(rate, container.teu))
            yield from receive_container(ctx, container, "rail")
        # imports were discharged from the vessel into the yard; load them onto the train while
        # slot capacity and the handling window allow.
        for container in imports:
            if loaded_teu + container.teu > cap + 1e-9:
                _roll(container.container_id)
                continue
            if container.location != "yard":
                # discharge handover still pending: race the yard arrival against the departure.
                arrival = ctx.wait_for_container_in_yard(container.container_id)
                slack = float(spec.departure_h) - ctx.now()
                if slack > 0:
                    yield arrival | env.timeout(slack)
                if container.location != "yard":
                    _roll(container.container_id)
                    continue
            rs = _pick_rs(ctx)
            yield from _rs_move(ctx, rs, _handle_h(rate, container.teu))
            yield from retrieve_container(ctx, container, "train")
            loaded_teu += container.teu
            train.loaded_teu += container.teu
        # departure: no earlier than departure_h; handling overruns emit 'train_delay'.
        if ctx.now() < float(spec.departure_h):
            yield env.timeout(float(spec.departure_h) - ctx.now())
        elif ctx.now() > float(spec.departure_h) + 1e-9:
            delay_h = ctx.now() - float(spec.departure_h)
            train.delay_h = delay_h
            ctx.emit("train_delay", train_id=train.train_id, delay_h=delay_h,
                     entity_type="train", entity_id=train.train_id)
        for container in imports:
            if container.location == "train":
                container.move_to("departed", ctx.now())
        ctx.emit("train_departure", train_id=train.train_id, teu=train.loaded_teu, track=spec.track,
                 dwell_h=ctx.now() - float(train.t_arrival),
                 entity_type="train", entity_id=train.train_id)


def _handle_h(rate_teu_per_h: float, teu: float) -> float:
    """Handling window share for one box at the rail load rate (hours)."""
    return teu / rate_teu_per_h if rate_teu_per_h > 0 else 0.0


def _pick_rs(ctx: SimContext):
    """Idle reach stacker with the lowest id (deterministic tie-break)."""
    idle = [rs for rs in ctx.reach_stackers.values() if rs.activity == "idle"]
    pool = idle or list(ctx.reach_stackers.values())
    return min(pool, key=lambda rs: rs.equipment_id)


def _rs_move(ctx: SimContext, rs: Any, handle_h: float) -> Generator[simpy.Event, Any, None]:
    """One reach-stacker move: RS resource + operator labour; duration >= the rail handling share."""
    env = ctx.env
    from port_twin.resources.stateful import _StateInterrupt

    rs.set_activity(ctx, "working")
    operator = ctx.labor.acquire("rs_operator", 1) if ctx.labor is not None else None
    try:
        if operator is not None:
            yield operator  # inside try: a labor strike may preempt the admitted operator (A-19)
        while True:
            try:
                yield rs.resource.when_available()
                with rs.resource.request() as admitted:
                    yield admitted
                    rng = ctx.rng(f"rail.rs.{rs.equipment_id}")
                    dur = max(float(rs.move_duration_h(rng, ctx)), handle_h)
                    rs.moves_done += 1
                    rs.busy_time_h += dur
                    yield env.timeout(dur)
                break
            except _StateInterrupt:  # capacity lost mid-move: A-19 retry
                rs.set_activity(ctx, "blocked", reason="event")
                continue
    finally:
        if operator is not None:
            ctx.labor.release("rs_operator", operator)
    rs.set_activity(ctx, "idle")