"""Generic resource states.

Gist §4: strike, storm, breakdown and maintenance are ONE mechanism. A-18, A-19.
"""
from __future__ import annotations

import enum
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import simpy
from simpy.exceptions import Interrupt


class AvailState(enum.Enum):
    """Availability state of any resource."""

    AVAILABLE = "available"
    DEGRADED = "degraded"
    DOWN = "down"


@dataclass(frozen=True)
class Constraint:
    """One active limitation on a resource (several may overlap).

    Attributes:
        source: event/cause id, e.g. 'cyclone_alpha', 'breakdown:QC3', 'weather:wind', 'maintenance'.
        cause: category for downtime-by-cause KPIs ('breakdown', 'maintenance', 'weather', 'labor',
            'event', 'system').
        capacity_factor: fraction of servers usable in [0,1] (0 = down).
        productivity_factor: service-rate multiplier in (0,1].
    """

    source: str
    cause: str
    capacity_factor: float = 1.0
    productivity_factor: float = 1.0


@dataclass
class _Holder:
    """One admitted process (interruptible for A-19 preemption unless ``sticky``)."""

    proc: simpy.Process
    priority: int
    since: float
    sticky: bool = False  # sticky holders (e.g. a berthed vessel's whole-stay lock) are never preempted


class _StateInterrupt(Interrupt):
    """Raised inside a preempted holder (A-19); caller may retry ``request()``."""


class _RequestCtx:
    """Context manager returned by ``StatefulResource.request`` (simpy convention).

    Usage::

        with res.request(priority) as admitted_event:
            yield admitted_event   # blocks while effective capacity is exhausted
            ...work...             # on capacity loss the process is interrupted with _StateInterrupt

    """

    def __init__(self, res: StatefulResource, priority: int, sticky: bool = False) -> None:
        self.res = res
        self.priority = priority
        self.sticky = sticky
        self.proc: Any = None

    def __enter__(self) -> simpy.Event:
        ev = self.res.env.event()
        self.proc = self.res.env.active_process  # the calling process
        self.res.env.process(self._wait_and_admit(ev))
        return ev

    def _wait_and_admit(self, ev: simpy.Event) -> Generator[simpy.Event, Any, Any]:
        """Wait until a server is free, then register the holder and admit the caller."""
        while not self.res._can_admit(self.priority):
            yield self.res._capacity_event
        self.res._holders.append(_Holder(self.proc, self.priority, self.res.env.now, self.sticky))
        self.res._arm_capacity_event()
        ev.succeed(None)

    def __exit__(self, *exc: Any) -> None:
        try:
            self.res._holders = [h for h in self.res._holders if h.proc is not self.proc]
        except RuntimeError:  # process already gone (GeneratorExit at teardown)
            return
        self.res._arm_capacity_event()


class StatefulResource:
    """Wraps a capacity-limited resource with composable constraints.

    Combination rule (A-18): effective capacity_factor = min over constraints; productivity = product;
    DOWN iff effective capacity_factor == 0. Every change is logged (event 'resource_state') and opens a new
    state interval (cause-attributed) so idle reasons and downtime split can be computed from the log.
    Interruption (A-19): work in progress is preempted and resumes with remaining time (optionally losing
    ``work_loss_fraction``); queued requests wait until capacity returns.
    """

    def __init__(self, env: simpy.Environment, resource_id: str, kind: str, base_capacity: int,
                 tags: list[str], ctx: Any) -> None:
        """Create the underlying ``simpy.PreemptiveResource`` with ``base_capacity`` and register tags."""
        self.env = env
        self.resource_id = resource_id
        self.kind = kind
        self.base_capacity = base_capacity
        self.tags = set(tags) | {kind, resource_id}
        self.ctx = ctx
        self._resource = simpy.PreemptiveResource(env, capacity=base_capacity)
        self._constraints: dict[str, Constraint] = {}
        self._state = AvailState.AVAILABLE
        self._holders: list[_Holder] = []
        self._capacity_event = env.event()
        self._available_evt = env.event()

    # ---- capacity bookkeeping
    def _capacity_factor(self) -> float:
        if not self._constraints:
            return 1.0
        return min(c.capacity_factor for c in self._constraints.values())

    def _productivity(self) -> float:
        p = 1.0
        for c in self._constraints.values():
            p *= c.productivity_factor
        return p

    def _can_admit(self, priority: int) -> bool:
        return self.effective_capacity > len(self._holders)

    def _arm_capacity_event(self) -> None:
        if not self._capacity_event.triggered:
            self._capacity_event.succeed(None)
        self._capacity_event = self.env.event()

    def _recompute(self) -> None:
        """Recompute state; evict holders over effective capacity (A-19); log; re-arm waiters."""
        cap_factor = self._capacity_factor()
        new_state = AvailState.DOWN if cap_factor <= 0.0 else (
            AvailState.DEGRADED if (cap_factor < 1.0 or self._productivity() < 1.0) else AvailState.AVAILABLE)
        changed = new_state != self._state
        self._state = new_state
        # evict lowest-priority holders until within capacity (preempt; they may retry).
        # NOTE: Process.interrupt(cause) throws a bare simpy Interrupt with `cause` attached - the
        # `except _StateInterrupt` retry loops in the processes would never catch that. Build the
        # Interruption event ourselves and swap its exception so the THROWN type is _StateInterrupt.
        # sticky holders (whole-stay locks, e.g. berthed vessels) are excluded: the closure stops NEW
        # admissions and the work resources, never a moored ship.
        while len(self._holders) > self.effective_capacity:
            victims = [h for h in self._holders if not h.sticky]
            if not victims:
                break  # over capacity but only sticky holders: new requests still block (_can_admit)
            victim = min(victims, key=lambda h: (h.priority, h.since))
            self._holders.remove(victim)
            self._interrupt(victim.proc, f"{self.resource_id} capacity lost")
        if changed:
            self._log_state(new_state)
            if self._state != AvailState.DOWN and not self._available_evt.triggered:
                self._available_evt.succeed(None)
                self._available_evt = self.env.event()
        self._arm_capacity_event()

    def _interrupt(self, proc: Any, cause: str) -> None:
        """Throw a catchable ``_StateInterrupt`` into ``proc`` (simpy-internal Interruption event)."""
        from simpy.events import Interruption

        if proc is self.env.active_process or not proc.is_alive:
            return  # never interrupt self / dead processes (simpy raises RuntimeError)
        iv = Interruption(proc, None)
        iv._value = _StateInterrupt(cause=cause)

    def _log_state(self, state: AvailState) -> None:
        """Emit 'resource_state' + open a StateTracker interval (cause attributed to active constraints).

        The interval lands on ``'<id>#state'`` - the AVAILABILITY dimension - so it never breaks the
        OCCUPANCY/BUSY chain ('occupied'/'working'/'idle') written by the processes on ``'<id>'``
        (berth_exclusivity cross-checks occupancy against the event log on the base entity id).
        """
        cause = ";".join(sorted({c.cause for c in self._constraints.values()})) or None
        if self.ctx is not None:
            # 'cause' is NOT part of the resource_state event vocabulary (metrics/events.py); it is
            # attributed on the StateTracker interval instead (downtime-by-cause reads intervals).
            self.ctx.emit("resource_state", resource_id=self.resource_id, kind=self.kind,
                          state=state.value, capacity=self.effective_capacity,
                          productivity=self._productivity())
            tracker = getattr(self.ctx, "tracker", None)
            if tracker is not None:
                tracker.track_state(f"{self.resource_id}#state", self.ctx.now(), state.value,
                                    reason=cause or "", cause=cause)

    def add_constraint(self, c: Constraint) -> None:
        """Activate a constraint (idempotent per ``source``), recompute effective state, log, wake waiters."""
        self._constraints[c.source] = c
        self._recompute()

    def remove_constraint(self, source: str) -> None:
        """Deactivate by source; recompute; log. Unknown source => no-op."""
        if source in self._constraints:
            del self._constraints[source]
            self._recompute()

    def set_ramp(self, source: str, target_factor: float, ramp_h: float) -> simpy.Process:
        """Linear (or step) recovery of a constraint's factor to 1 over ramp_h (recovery_ramp_h)."""
        def ramp() -> Generator[simpy.Event, Any, Any]:
            if ramp_h <= 0:
                self.remove_constraint(source)
                return
            start = self.env.now
            c = self._constraints.get(source)
            if c is None:
                return
            start_cf, start_pf = c.capacity_factor, c.productivity_factor
            step = max(1e-6, ramp_h / 10.0)
            while self.env.now < start + ramp_h - 1e-9:
                frac = min(1.0, (self.env.now - start) / ramp_h)
                self._constraints[source] = Constraint(
                    source, c.cause,
                    start_cf + (target_factor - start_cf) * frac,
                    start_pf + (1.0 - start_pf) * frac)
                self._recompute()
                yield self.env.timeout(step)
            self.remove_constraint(source)

        return self.env.process(ramp())

    @property
    def state(self) -> AvailState:
        """Current availability state."""
        return self._state

    @property
    def effective_capacity(self) -> int:
        """floor(base_capacity * capacity_factor) servers currently usable."""
        return int(self.base_capacity * self._capacity_factor() + 1e-9)

    @property
    def productivity(self) -> float:
        """Current service-rate multiplier; callers divide sampled durations by it."""
        return self._productivity()

    def request(self, priority: int = 0, sticky: bool = False) -> _RequestCtx:
        """Request one server (blocks while effective capacity exhausted). ``sticky`` holders are
        never preempted by capacity loss - use for whole-lifecycle locks (berth for a vessel stay)."""
        return _RequestCtx(self, priority, sticky)

    def service_time(self, nominal_h: float) -> float:
        """nominal_h / productivity (inf if DOWN - caller must wait on ``when_available`` instead)."""
        if self._state == AvailState.DOWN:
            return float("inf")
        return nominal_h / self._productivity()

    def when_available(self) -> simpy.Event:
        """Event succeeding when state != DOWN (no polling)."""
        if self._state != AvailState.DOWN:
            return self.env.timeout(0)
        return self._available_evt