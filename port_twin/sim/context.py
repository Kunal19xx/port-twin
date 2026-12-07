"""Shared simulation context (no globals)."""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import numpy as np

from port_twin.config.schema import SimConfig
from port_twin.data.schemas import TerminalData
from port_twin.metrics.events import validate_event
from port_twin.metrics.log import EventLog, StateTracker
from port_twin.policies.base import PolicyBundle
from port_twin.rng.streams import StreamFactory

if TYPE_CHECKING:
    import simpy


class SimContext:
    """Everything processes need.

    Attributes: env, cfg (SimConfig), data (TerminalData), streams
    (StreamFactory), dists ({path: Distribution}), policies (PolicyBundle), log (EventLog), tracker
    (StateTracker), registry (ResourceRegistry), berths, quay_cranes, yard_blocks, itvs, reach_stackers,
    vessels, containers (id->entity), gate_in, gate_out, rail_tracks (StatefulResource), transport_queue,
    labor (LaborPool), weather_state, berth_changed (simpy.Event, re-armed on each change),
    yard_space_waiters (blocked yard receives), transport_wake (dispatcher wake event),
    transport_seq (ITV job counter).
    """

    def __init__(self, env: simpy.Environment, cfg: SimConfig, data: TerminalData,
                 policies: PolicyBundle, log: EventLog, tracker: StateTracker,
                 streams: StreamFactory) -> None:
        """Store references; resource dicts empty (filled by ``engine.build``)."""
        self.env = env
        self.cfg = cfg
        self.data = data
        self.policies = policies
        self.log = log
        self.tracker = tracker
        self.streams = streams

        # distributions ({config path: Distribution}), built lazily by the engine.
        self.dists: dict[str, Any] = {}

        # entities and resources (filled by engine.build).
        self.registry: Any = None
        self.berths: dict[str, Any] = {}
        self.quay_cranes: dict[str, Any] = {}
        self.yard_blocks: dict[str, Any] = {}
        self.itvs: dict[str, Any] = {}
        self.reach_stackers: dict[str, Any] = {}
        self.vessels: dict[str, Any] = {}
        self.containers: dict[str, Any] = {}
        self.gate_in: Any = None
        self.gate_out: Any = None
        self.rail_tracks: Any = None
        self.transport_queue: list[Any] = []  # pending ITV job dicts (transport_process.create_job)
        self.transport_seq: int = 0
        self.transport_wake: simpy.Event = env.event()

        # disruption/state surfaces.
        self.labor: Any = None
        self.weather_state: dict[str, float] = {"wind_ms": 0.0, "rain_mm_h": 0.0, "visibility_km": 100.0}
        # vessel movements (berthing/unberthing decisions) blocked by weather (A-17); in-stay vessels
        # are never preempted - the gate lives in the berth-decision loop.
        self.vessel_move_blocked: bool = False
        self._vessel_move_waiters: list[simpy.Event] = []
        self.berth_changed: simpy.Event = env.event()
        self.berth_changed.succeed()

        # anchorage occupancy (unlimited capacity when cfg.topology.anchorage_capacity is None).
        self.anchorage_count: int = 0

        # vessel-waiting list (ordered by the berth policy) and per-vessel service-completion events.
        self.waiting: list[Any] = []
        self.service_done: dict[str, simpy.Event] = {}
        self._berth_waiters: list[simpy.Event] = []

        # yard-space waiters (receive_container blocks when no block can accept; A-09).
        self.yard_space_waiters: list[simpy.Event] = []
        # yard-arrival notifications: pickups (truck OUT / train load) must not start before the
        # discharge handover has put the box in a block.
        self.yard_arrived: set[str] = set()
        self._container_waiters: dict[str, list[simpy.Event]] = {}

    def now(self) -> float:
        """env.now (hours)."""
        return float(self.env.now)

    def rng(self, name: str) -> np.random.Generator:
        """``streams.stream(name)`` - the ONLY way processes obtain randomness (CRN, A-21)."""
        return self.streams.stream(name)

    def spawn_rng(self, name: str) -> np.random.Generator:
        """A fresh (independent) stream for child processes (breakdowns etc.), still CRN-keyed."""
        return self.streams.fresh(name)

    def emit(self, event_type: str, **fields: Any) -> None:
        """Validate against ``metrics.events`` schema and append to the log (O(1))."""
        validate_event(event_type, fields)
        self.log.record(self.env.now, event_type, **fields)

    def wait_for_berth_change(self, extra: float = 0.0) -> simpy.Event:
        """Event a waiting vessel yields; succeeded by ``notify_berth_changed``.

        Optionally succeeds after ``extra`` hours (tide-wake timer).
        """
        evt = self.env.event()
        self._berth_waiters.append(evt)
        if extra > 0:
            self.env.process(self._later_succeed(evt, extra))
        return evt

    def _later_succeed(self, evt: simpy.Event, delay_h: float) -> Generator[simpy.Event, None, None]:
        """Helper generator process: succeed ``evt`` after ``delay_h`` hours (tide-wake)."""
        yield self.env.timeout(delay_h)
        self._succeed(evt)

    def notify_berth_changed(self) -> None:
        """Succeed all registered berth-waiter events so waiting vessels re-evaluate (no polling)."""
        for evt in self._berth_waiters:
            self._succeed(evt)
        self._berth_waiters = []

    def wait_for_vessel_movement_resume(self) -> simpy.Event:
        """Event a vessel-waiting process yields while ``vessel_move_blocked``; succeeds on resume."""
        if not self.vessel_move_blocked:
            return self.env.timeout(0)
        evt = self.env.event()
        self._vessel_move_waiters.append(evt)
        return evt

    def notify_vessel_movement_resumed(self) -> None:
        """Wake vessel processes blocked on low visibility."""
        for evt in self._vessel_move_waiters:
            self._succeed(evt)
        self._vessel_move_waiters = []

    def wait_for_yard_space(self) -> simpy.Event:
        """Event a blocked yard receive yields; succeeded by ``notify_yard_space``."""
        evt = self.env.event()
        self.yard_space_waiters.append(evt)
        return evt

    def notify_yard_space(self) -> None:
        """Succeed all yard-space waiters (a block just released capacity)."""
        for evt in self.yard_space_waiters:
            self._succeed(evt)
        self.yard_space_waiters = []

    def notify_container_yard(self, container_id: str) -> None:
        """Record a yard arrival and wake anyone waiting for this container to reach a block."""
        self.yard_arrived.add(container_id)
        for evt in self._container_waiters.pop(container_id, []):
            self._succeed(evt)

    def wait_for_container_in_yard(self, container_id: str) -> simpy.Event:
        """Event succeeding once ``container_id`` has been received into the yard (immediate if done)."""
        if container_id in self.yard_arrived:
            return self.env.timeout(0)
        evt = self.env.event()
        self._container_waiters.setdefault(container_id, []).append(evt)
        return evt

    def _succeed(self, evt: simpy.Event) -> None:
        if not evt.triggered:
            evt.succeed()