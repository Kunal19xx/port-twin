"""Vessel lifecycle. Gist §4.3. A-06, A-07, A-08, A-25."""
from __future__ import annotations

import math
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import simpy

from port_twin.distributions.factory import build_distribution
from port_twin.entities.berth import Berth

if TYPE_CHECKING:
    from port_twin.config.schema import DistSpec
    from port_twin.entities.vessel import Vessel
    from port_twin.sim.context import SimContext


def _quantity_hours(ctx: SimContext, qty: float | DistSpec, stream: str) -> float:
    """Resolve a ``float | DistSpec`` config quantity to hours using a named RNG stream (A-21)."""
    if isinstance(qty, float | int):
        return float(qty)
    return float(build_distribution(qty).sample(ctx.rng(stream)))


def _tide_feasible(ctx: SimContext, vessel: Vessel, berth: Berth, now_h: float) -> bool:
    """Draft + UKC fits berth depth at ``now_h`` including tide (A-07)."""
    tide_cfg = ctx.cfg.environment.tide
    tide = (tide_cfg.amplitude_m * math.sin(2.0 * math.pi * (now_h - tide_cfg.phase_h) / tide_cfg.period_h)
            if tide_cfg.amplitude_m > 0 else 0.0)
    # 1e-9 m tolerance: the tide solver returns the exact window crossing where float error can
    # leave the comparison a few ULPs short of equality.
    return bool(vessel.record.draft_m + tide_cfg.under_keel_clearance_m
                <= berth.spec.depth_m + tide + 1e-9)


def _next_tide_ok_time(ctx: SimContext, vessel: Vessel, berth: Berth, now_h: float) -> float:
    """Earliest time >= now_h at which the tide window admits the vessel.

    Jumps straight to the next window (no polling).

    Tide(t) = A*sin(2*pi*(t - phase)/P); feasible while A*sin(theta) >= need, need = draft+UKC-depth.
    The feasible set is theta in [asin(need/A), pi - asin(need/A)] (mod 2*pi). need <= -A: always open;
    need >= A: never open (returns now; the caller diverts on max_wait).
    """
    tide_cfg = ctx.cfg.environment.tide
    amp, period, phase = tide_cfg.amplitude_m, tide_cfg.period_h, tide_cfg.phase_h
    need = vessel.record.draft_m + tide_cfg.under_keel_clearance_m - berth.spec.depth_m
    if amp <= 0 or need <= -amp or need >= amp:
        return now_h
    if _tide_feasible(ctx, vessel, berth, now_h):
        return now_h
    two_pi = 2.0 * math.pi
    theta = math.asin(need / amp)  # tide crosses ``need`` rising at phase offset theta
    # The window opens at phase ``theta`` of each cycle; scan cycles around now for the first opening >= now.
    k_now = int((now_h - phase) / period)
    for k in range(k_now - 1, k_now + 3):
        window_start = phase + (theta + k * two_pi) * period / two_pi
        if window_start >= now_h:
            return window_start
    return now_h  # pragma: no cover - unreachable for k up to +2 within any sane horizon


def vessel_lifecycle(ctx: SimContext, vessel: Vessel) -> Generator[simpy.Event, Any, None]:
    """SimPy generator for one vessel call.

    1. Timeout to actual ETA; emit vessel_arrival; join anchorage (capacity overflow => 'vessel_diverted').
    2. Loop: ``policies.berth.decide``; if none, wait on ``ctx.berth_changed`` (no polling); divert if wait
       exceeds demand.max_wait_before_divert_h (A-25) -> 'vessel_diverted'.
    3. Acquire pilot/tug labor (A-08), claim the berth resource, wait for the tide/draft window if needed
       (A-07), apply berthing time; emit berth_start.
    4. Crane policy -> ``quay_process.work_vessel``; wait for completion.
    5. Wait for export boxes until cutoff (``export_cutoff_h_before_etd``); missing => 'container_rolled'.
    6. Unberthing (pilot/tug), release berth, emit vessel_departure, notify ``berth_changed``.

    Invariant: arrival <= berth_start <= service_end <= departure.
    """
    env = ctx.env
    rec = vessel.record
    # 1. arrival (engine spawns the process at t=0; sleep to actual ETA)
    vessel.t_arrival = float(rec.actual_eta_h)
    yield env.timeout(max(0.0, float(rec.actual_eta_h)))
    vessel.status = "anchorage"
    ctx.emit("vessel_arrival", vessel_class=rec.vessel_class, scheduled_eta_h=rec.scheduled_eta_h,
             actual_eta_h=rec.actual_eta_h, priority=rec.priority, entity_type="vessel",
             entity_id=vessel.vessel_id)

    # anchorage capacity (None = unlimited); overflow => diverted immediately (no anchorage queue modelled)
    cap = ctx.cfg.topology.anchorage_capacity
    if cap is not None:
        if getattr(ctx, "anchorage_count", 0) >= cap:
            vessel.status = "diverted"
            ctx.emit("vessel_diverted", vessel_class=rec.vessel_class, wait_h=0.0, entity_type="vessel",
                     entity_id=vessel.vessel_id)
            return
        ctx.anchorage_count += 1

    # 2. wait for a berth decision (no polling: berth_changed re-armed by the engine on release)
    ctx.waiting.append(vessel)
    berth = None
    max_wait = ctx.cfg.demand.max_wait_before_divert_h
    while berth is None:
        # weather gate (A-17): vessel movements blocked below min visibility - wake on resume, no polling.
        if ctx.vessel_move_blocked:
            yield ctx.wait_for_vessel_movement_resume()
            continue
        decision = ctx.policies.berth.decide(vessel, list(ctx.waiting),
                                             sorted(ctx.berths.values(), key=lambda b: b.spec.berth_id), ctx)
        now = ctx.now()
        if decision.berth_id is not None:
            candidate = ctx.berths[decision.berth_id]
            if candidate.current_vessel is None and _tide_feasible(ctx, vessel, candidate, now):
                # Commit the berth NOW (before suspending on the resource request): a berthed-but-not-
                # yet-admitted vessel must not look free, else a follower double-commits the same berth
                # and serializes the quay (M/M/c verification depends on true parallel berths).
                candidate.current_vessel = vessel
                berth = candidate
                break
            # tide window not open for the proposed berth: jump to the next feasible opening (no polling)
            wake = _next_tide_ok_time(ctx, vessel, candidate, now)
        else:
            # no berth proposed (e.g. all windows closed): earliest opening over berths that CAN host
            # this vessel at high tide (berths never feasible are skipped, else min() is pinned at now).
            amp = ctx.cfg.environment.tide.amplitude_m
            openings = [_next_tide_ok_time(ctx, vessel, b, now) for b in ctx.berths.values()
                        if vessel.record.draft_m + ctx.cfg.environment.tide.under_keel_clearance_m
                        - b.spec.depth_m < amp]
            wake = min(openings) if openings else now
        # divert check (A-25), then sleep until the earlier of: tide window, divert deadline, berth change
        if max_wait is not None and now - vessel.t_arrival > max_wait:
            ctx.waiting.remove(vessel)
            _leave_anchorage(ctx)
            vessel.status = "diverted"
            ctx.emit("vessel_diverted", vessel_class=rec.vessel_class,
                     wait_h=now - vessel.t_arrival, entity_type="vessel", entity_id=vessel.vessel_id)
            return
        extra = max(0.0, wake - now)
        if max_wait is not None:  # wake at the divert deadline (epsilon so '>' holds) to re-check
            extra = min(extra, max(1e-6, vessel.t_arrival + max_wait + 1e-6 - now))
        yield ctx.wait_for_berth_change(extra=extra)

    # 3. pilot/tug labour (A-08) + berthing; claim the berth resource. ``service_start`` marks the beginning
    # of the ship's time at the berth (berthing + work + unberthing); wait_h ends here.
    ctx.waiting.remove(vessel)  # no longer waiting: FCFS order must skip berthed vessels
    if ctx.labor is not None:  # labor pool built in Phase 5: berthing movement needs pilot + tug crew
        for _role in ("pilot", "tug_crew"):
            _ev = ctx.labor.acquire(_role, 1)
            yield _ev
            ctx.labor.release(_role, _ev)
    # The berth holder must stay registered for the whole stay at the quay: everything from
    # admission to departure lives INSIDE the request context so __exit__ releases only at the end.
    # sticky: the whole-stay berth lock must survive closures/breakdowns (a moored ship is not preempted);
    # the lock also keeps new admissions blocked while the berth resource is DOWN.
    with berth.resource.request(sticky=True) as admit_evt:
        yield admit_evt
        ctx.tracker.track_state(berth.spec.berth_id, ctx.now(), "occupied")
        vessel.berth_id = berth.spec.berth_id
        berth.current_vessel = vessel
        vessel.status = "berthing"
        vessel.t_berth_start = ctx.now()
        vessel.t_service_start = ctx.now()
        ctx.emit("service_start", berth_id=berth.spec.berth_id, cranes=0, entity_type="vessel",
                 entity_id=vessel.vessel_id)
        yield env.timeout(_quantity_hours(ctx, ctx.cfg.service.berthing_time_h,
                                       "service.berthing"))
        # closure gate: operations cannot BEGIN at a berth that is DOWN (e.g. a cyclone landing
        # mid-berthing) - berth_start waits for reopening; the moored ship itself is unaffected.
        yield berth.resource.when_available()
        ctx.emit("berth_start", berth_id=berth.spec.berth_id, entity_type="vessel",
                 entity_id=vessel.vessel_id)
        vessel.status = "working"

        # 4. quay work via crane policy; wait for the vessel-scoped completion event.
        available = [c for c in ctx.quay_cranes.values() if c.spec.home == berth.spec.berth_id]
        cranes = ctx.policies.crane.assign(vessel, available, ctx)
        vessel.cranes = len(cranes)
        done = env.event()
        ctx.service_done[vessel.vessel_id] = done
        from port_twin.sim.quay_process import work_vessel

        env.process(work_vessel(ctx, vessel, cranes))
        yield done
        t_work_done = ctx.now()

        # 5. container handover (Phase 4). Discharged imports/transshipments go to the yard in the
        # background (pickups happen much later); export boxes must be at the quay by the cutoff
        # (ETD - export_cutoff_h_before_etd) - boxes still elsewhere roll to the next call.
        from port_twin.sim.transport_process import create_job
        from port_twin.sim.yard_process import receive_container

        for container in sorted(
                (c for c in ctx.containers.values() if c.record.vessel_id == vessel.vessel_id
                 and c.record.flow in ("import", "transshipment")),
                key=lambda c: c.container_id):
            env.process(receive_container(ctx, container, "quay"))
        cutoff_h = float(rec.scheduled_etd_h) - float(ctx.cfg.service.export_cutoff_h_before_etd)
        jobs = []
        for container in sorted(
                (c for c in ctx.containers.values() if c.record.vessel_id == vessel.vessel_id
                 and c.record.flow == "export"),
                key=lambda c: c.container_id):
            if container.location in ("itv", "quay"):
                continue  # already delivered to the quay by an ITV job
            if container.location == "yard":
                # all jobs created up-front so ITVs work them in parallel.
                jobs.append((container, create_job(ctx, container, str(container.block_id),
                                                   berth.spec.berth_id, due_h=cutoff_h)))
            else:
                ctx.emit("container_rolled", container_id=container.container_id,
                         from_vessel_id=vessel.vessel_id, to_vessel_id="",
                         entity_type="container", entity_id=container.container_id)
        for container, job in jobs:
            remaining = cutoff_h - ctx.now()
            if remaining <= 0:
                ctx.emit("container_rolled", container_id=container.container_id,
                         from_vessel_id=vessel.vessel_id, to_vessel_id="",
                         entity_type="container", entity_id=container.container_id)
                continue
            yield job["done_event"] | env.timeout(remaining)
            if job["done_event"].triggered:
                container.move_to("vessel", ctx.now())
            else:  # could not reach the quay before the cutoff: roll to the next call
                ctx.emit("container_rolled", container_id=container.container_id,
                         from_vessel_id=vessel.vessel_id, to_vessel_id="",
                         entity_type="container", entity_id=container.container_id)

        # 6. unberthing + release. The service window ends unberthing_h after the crane work: export
        # cutoff waits / customs holds may delay the DEPARTURE (turnaround) but never the service KPI
        # (the degenerate 1v1b anchor is berthing + work + unberthing, hand-calculable).
        if ctx.labor is not None:  # unberthing movement: pilot + tug crew again
            for _role in ("pilot", "tug_crew"):
                _ev = ctx.labor.acquire(_role, 1)
                yield _ev
                ctx.labor.release(_role, _ev)
        unberthing_h = _quantity_hours(ctx, ctx.cfg.service.unberthing_time_h, "service.unberthing")
        yield env.timeout(unberthing_h)
        vessel.t_service_end = t_work_done + unberthing_h
        vessel.t_departure = ctx.now()
        vessel.status = "departed"
        ctx.emit("service_end", berth_id=berth.spec.berth_id, entity_type="vessel",
                 entity_id=vessel.vessel_id)
        ctx.emit("vessel_departure", berth_id=berth.spec.berth_id,
                 wait_h=vessel.t_berth_start - vessel.t_arrival,
                 service_h=vessel.t_service_end - vessel.t_service_start,
                 turnaround_h=vessel.t_departure - vessel.t_arrival,
                 entity_type="vessel", entity_id=vessel.vessel_id)
        berth.current_vessel = None
        ctx.tracker.track_state(berth.spec.berth_id, ctx.now(), "idle")
        berth.busy_time_h = ctx.now() - vessel.t_berth_start
        _leave_anchorage(ctx)
        ctx.notify_berth_changed()



def _leave_anchorage(ctx: SimContext) -> None:
    """Decrement the anchorage occupancy counter (no-op when capacity is unlimited)."""
    if ctx.cfg.topology.anchorage_capacity is not None:
        ctx.anchorage_count = max(0, ctx.anchorage_count - 1)