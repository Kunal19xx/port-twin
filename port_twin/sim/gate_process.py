"""Gate. A-12, A-13."""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import simpy

from port_twin.entities.rail import Truck
from port_twin.distributions.factory import build_distribution

if TYPE_CHECKING:
    from port_twin.data.schemas import GateAppointment
    from port_twin.sim.context import SimContext

_EPS = 1e-9  # float tolerance (same convention as the rest of the sim)


def _gate_service_h(ctx: SimContext) -> float:
    """``service.gate_service_min`` / 60 with the rain slow-down factor when rain exceeds threshold."""
    dist = getattr(ctx, "_gate_service_dist", None)
    if dist is None:
        dist = ctx._gate_service_dist = build_distribution(ctx.cfg.service.gate_service_min)
    rng = ctx.rng("gate.service")
    dur_h = float(dist.sample(rng)) / 60.0
    env_cfg = ctx.cfg.environment
    if float(ctx.weather_state.get("rain_mm_h", 0.0)) >= env_cfg.rain_gate_slow_mm_h:
        dur_h /= env_cfg.rain_gate_slow_factor
    return dur_h


def _next_open_time(ctx: SimContext, t: float) -> float:
    """Earliest time >= t inside the gate's open hours (None = 24/7 => t unchanged)."""
    hours = ctx.cfg.topology.gate.open_hours
    if not hours:
        return t
    while True:
        day = int(t // 24)
        tod = t - day * 24.0
        for start_h, end_h in sorted(hours):
            if start_h <= tod < end_h:
                return t
            if tod < start_h:
                return day * 24.0 + float(start_h)
        t = (day + 1) * 24.0  # past the last window: try the next day


def gate_arrivals(ctx: SimContext) -> Generator[simpy.Event, Any, None]:
    """Spawn ``truck_visit`` per appointment at actual_arrival_h (respect gate open hours / appointment policy)."""
    env = ctx.env
    for appt in sorted(ctx.data.gate_appointments,
                       key=lambda a: (a.actual_arrival_h, a.truck_id)):
        t = max(ctx.now(), _next_open_time(ctx, float(appt.actual_arrival_h)))
        slot = ctx.policies.gate.assign_slot(appt, ctx)
        if slot is not None:
            t = max(t, float(slot))
        if t > ctx.now():
            yield env.timeout(t - ctx.now())
        env.process(truck_visit(ctx, appt))


def truck_visit(ctx: SimContext, appointment: GateAppointment) -> Generator[simpy.Event, Any, None]:
    """Queue at lanes_in/out -> clerk (labor) -> service ``service.gate_service_min`` x rain factor ->
    IN: yard receive; OUT: wait customs release then retrieve -> exit. Emit 'truck_gate_in','truck_gate_out'
    (wait, turnaround, on_time)."""
    env = ctx.env
    truck = Truck(appointment)
    truck.t_arrival = ctx.now()
    from port_twin.resources.stateful import _StateInterrupt

    lanes = ctx.gate_in if appointment.direction == "IN" else ctx.gate_out
    while True:  # A-19: a gate closure mid-visit preempts the truck; retry from scratch on reopen
        try:
            yield from _truck_visit_once(ctx, truck, appointment, lanes)
            break
        except _StateInterrupt:
            continue


def _truck_visit_once(ctx: SimContext, truck: Truck, appointment: GateAppointment,
                      lanes: Any) -> Generator[simpy.Event, Any, None]:
    """One attempt of a truck visit (wrapped by the A-19 retry loop in ``truck_visit``)."""
    env = ctx.env
    with lanes.request() as admitted:
        yield admitted
        truck.wait_h = ctx.now() - truck.t_arrival
        truck.on_time = truck.t_arrival <= float(appointment.appointment_h) + _EPS  # noqa: F841
        truck.t_gate_in = ctx.now()
        ctx.emit("truck_gate_in", truck_id=truck.truck_id, container_id=truck.container_id,
                 wait_h=truck.wait_h, on_time=bool(truck.on_time),
                 entity_type="truck", entity_id=truck.truck_id)
        clerk = ctx.labor.acquire("gate_clerk", 1) if ctx.labor is not None else None
        if clerk is not None:
            yield clerk
        try:
            yield env.timeout(_gate_service_h(ctx))
            container = ctx.containers.get(appointment.container_id)
            if appointment.direction == "IN":
                if container is not None:
                    from port_twin.sim.yard_process import receive_container

                    yield from receive_container(ctx, container, "gate")
            else:
                if container is not None:
                    from port_twin.sim.yard_process import retrieve_container

                    # import pickup may precede the discharge handover: wait for the yard arrival.
                    if container.location != "yard":
                        yield ctx.wait_for_container_in_yard(container.container_id)
                    yield from retrieve_container(ctx, container, "gate")
                    container.move_to("departed", ctx.now())
        finally:
            if clerk is not None:
                ctx.labor.release("gate_clerk", clerk)
        truck.t_gate_out = ctx.now()
        truck.turnaround_h = truck.t_gate_out - truck.t_gate_in
        ctx.emit("truck_gate_out", truck_id=truck.truck_id, container_id=truck.container_id,
                 turnaround_h=truck.turnaround_h, entity_type="truck", entity_id=truck.truck_id)