"""Internal transport (ITV). A-10."""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import simpy

if TYPE_CHECKING:
    from port_twin.entities.container import Container
    from port_twin.entities.equipment import TerminalTruck
    from port_twin.sim.context import SimContext

_EPS = 1e-9  # float tolerance (same convention as the rest of the sim)


def _distance(ctx: SimContext, origin: str, destination: str) -> float:
    """Metres between two nodes (block/berth ids), symmetric lookup in the distance matrix."""
    d = ctx.data.distances.get((origin, destination))
    if d is None:
        d = ctx.data.distances.get((destination, origin))
    if d is None:
        msg = f"no distance between nodes '{origin}' and '{destination}'"
        raise KeyError(msg)
    return float(d)


def create_job(ctx: SimContext, container: Container, origin: str, destination: str, due_h: float) -> dict:
    """Job dict {container, origin, destination, created_h, due_h, done_event}; put on queue; wake dispatcher."""
    ctx.transport_seq += 1
    job = {
        "job_id": f"JOB{ctx.transport_seq:07d}",
        "container": container,
        "origin": origin,
        "destination": destination,
        "created_h": ctx.now(),
        "due_h": float(due_h),
        "done_event": ctx.env.event(),
        "distance_m": _distance(ctx, origin, destination),
        "empty_m": 0.0,
        "loaded_m": 0.0,
        "wait_h": 0.0,
        "lateness_h": 0.0,
    }
    ctx.transport_queue.append(job)
    _wake_dispatcher(ctx)
    return job


def _wake_dispatcher(ctx: SimContext) -> None:
    """Succeed the dispatcher's current wake event (it re-arms right after matching)."""
    evt = ctx.transport_wake
    if not evt.triggered:
        evt.succeed()


def _match(ctx: SimContext) -> None:
    """One matching pass: policy pairs idle vehicles with pending jobs; spawn execute_job per pair."""
    idle = [v for v in ctx.itvs.values() if v.activity == "idle"]
    if not idle or not ctx.transport_queue:
        return
    pairs = ctx.policies.dispatch.select(idle, list(ctx.transport_queue), ctx)
    for vehicle, job in pairs:
        if job in ctx.transport_queue:  # may have been taken earlier in this same pass
            ctx.transport_queue.remove(job)
            vehicle.activity = "assigned"  # dispatcher bookkeeping; execute_job sets tracked activity
            ctx.env.process(execute_job(ctx, vehicle, job))


def transport_dispatcher(ctx: SimContext) -> Generator[simpy.Event, Any, None]:
    """Event-driven: on job-created/vehicle-freed call ``policies.dispatch.select`` and start ``execute_job``."""
    while True:
        evt = ctx.env.event()
        ctx.transport_wake = evt
        _match(ctx)
        yield evt


def execute_job(ctx: SimContext, vehicle: TerminalTruck, job: dict) -> Generator[simpy.Event, Any, None]:
    """Drive empty to origin, wait lift, drive loaded to destination (distance matrix), signal done, idle;
    emit 'itv_job' with empty_m, loaded_m, wait_h, lateness_h. Driver via labor pool."""
    from port_twin.resources.stateful import _StateInterrupt
    from port_twin.sim.yard_process import retrieve_container

    env = ctx.env
    res = vehicle.resource
    container: Container = job["container"]
    origin: str = job["origin"]
    destination: str = job["destination"]
    job["wait_h"] = ctx.now() - float(job["created_h"])
    while True:
        try:
            yield res.when_available()
            with res.request() as admitted:
                yield admitted
                job["wait_h"] = ctx.now() - float(job["created_h"])
                vehicle.set_activity(ctx, "working")
                driver = ctx.labor.acquire("itv_driver", 1) if ctx.labor is not None else None
                if driver is not None:
                    yield driver
                try:
                    # lift at the yard origin: hand the box to the ITV (emits 'yard_out' + rehandles).
                    if container.location == "yard" and str(container.block_id) == origin:
                        yield from retrieve_container(ctx, container, "itv")
                    # drive empty to the origin node (first job of the day starts wherever it idled).
                    if vehicle.location is not None and vehicle.location != origin:
                        d_empty = _distance(ctx, vehicle.location, origin)
                        job["empty_m"] = float(d_empty)
                        if d_empty > 0:
                            rng = ctx.rng(f"transport.itv.{vehicle.equipment_id}")
                            yield env.timeout(vehicle.travel_time_h(d_empty, rng, ctx))
                    vehicle.location = origin
                    # drive loaded to the destination node.
                    rng = ctx.rng(f"transport.itv.{vehicle.equipment_id}")
                    loaded_h = vehicle.travel_time_h(float(job["distance_m"]), rng, ctx)
                    job["loaded_m"] = float(job["distance_m"])
                    yield env.timeout(loaded_h)
                    vehicle.location = destination
                    # container lands: berths are the quay node on the legal-transition table.
                    node = "quay" if destination in ctx.berths else destination
                    container.move_to(node, ctx.now())
                    job["lateness_h"] = max(0.0, ctx.now() - float(job["due_h"]))
                    ctx.emit("itv_job", job_id=job["job_id"], container_id=container.container_id,
                             from_node=origin, to_node=destination, distance_m=float(job["distance_m"]),
                             empty_m=float(job["empty_m"]), loaded_m=float(job["loaded_m"]),
                             wait_h=float(job["wait_h"]), lateness_h=float(job["lateness_h"]),
                             entity_type="itv", entity_id=vehicle.equipment_id)
                    if not job["done_event"].triggered:
                        job["done_event"].succeed()
                finally:
                    if driver is not None:
                        ctx.labor.release("itv_driver", driver)
                vehicle.set_activity(ctx, "idle")
            break
        except _StateInterrupt:  # capacity lost mid-job (weather/breakdown): A-19 retry from scratch
            vehicle.set_activity(ctx, "blocked", reason="event")
            continue
    _wake_dispatcher(ctx)