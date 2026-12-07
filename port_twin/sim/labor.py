"""Labor pool. A-16."""
from __future__ import annotations

from collections.abc import Generator
from typing import Any


class LaborPool:
    """Headcount per role per shift from ``cfg.labor`` (binomial absenteeism drawn from stream 'labor.<role>')."""

    def __init__(self, ctx) -> None:
        """Build per-role StatefulResource (tag 'labor:<role>') so strikes/epidemics use the same mechanism."""
        from port_twin.resources.stateful import StatefulResource

        self.ctx = ctx
        self.env = ctx.env
        labor_cfg = ctx.cfg.labor
        self.planned: dict[str, int] = dict(labor_cfg.headcount)
        self.available: dict[str, int] = dict(labor_cfg.headcount)
        self.overtime_h: dict[str, float] = {role: 0.0 for role in self.planned}
        self._pools: dict[str, Any] = {}
        self._pending: dict[str, int] = {role: 0 for role in self.planned}
        self._slots: dict[str, list[int]] = {}  # role -> free worker-slot indices (utilisation intervals)
        self._ot_until: dict[str, float] = {}
        self._requests: dict[Any, tuple[str, Any]] = {}  # admit event -> (role, _RequestCtx)
        for role, headcount in sorted(self.planned.items()):
            res = StatefulResource(ctx.env, f"labor:{role}", "labor", max(0, headcount),
                                   ["labor", role, f"labor:{role}"], ctx)
            self._pools[role] = res
            self._slots[role] = list(range(headcount))
            ctx.registry.register(res)
            ctx.tracker.track_state(f"labor:{role}", 0.0, "idle")
            ctx.emit("resource_state", resource_id=f"labor:{role}", kind="labor", state="available",
                     capacity=headcount, productivity=1.0, entity_type="resource",
                     entity_id=f"labor:{role}")

    # ---- acquisition (caller yields the returned event, works, then calls release)
    def acquire(self, role: str, count: int = 1):
        """Request one worker; blocks when headcount (incl. overtime allowance) exhausted; records shortfall
        wait for the 'shortfall_hours' KPI."""
        res = self._pools[role]
        self._pending[role] += count
        t0 = self.ctx.now()
        req = res.request()
        admitted = req.__enter__()  # spawns the waiter process; holder stays registered until release()

        def record() -> Generator[Any, Any, Any]:
            yield admitted
            wait_h = self.ctx.now() - t0
            self._pending[role] = max(0, self._pending[role] - count)
            slot = self._take_slot(role)  # taken at admission: waiters must not race for one index
            if slot is not None:
                self.ctx.tracker.track_state(f"labor:{role}#{slot}", self.ctx.now(), "working")
            if wait_h > 1e-9:
                self._shortfall(role, wait_h)

        self.env.process(record())
        self._requests[admitted] = (role, req)
        return admitted

    def _take_slot(self, role: str) -> int | None:
        """Lowest free worker-slot index for busy-time intervals (None if the pattern is exhausted)."""
        busy = {int(s.rsplit("#", 1)[1]) for s in getattr(self.ctx.tracker, "_intervals", {})
                if s.startswith(f"labor:{role}#")}
        free = [i for i in self._slots[role] if i not in busy]
        return free[0] if free else None

    def _shortfall(self, role: str, wait_h: float) -> None:
        """Emit a shortfall event once a waited-on request is admitted (missing = planned - available)."""
        missing = max(0, self.planned[role] - self.available[role])
        self.ctx.emit("labor_shortfall", role=role, shift=self._current_shift(), missing=missing,
                      wait_h=wait_h, entity_type="resource", entity_id=f"labor:{role}")

    def release(self, role: str, request) -> None:
        """Release a worker (``request`` is the event returned by ``acquire``)."""
        entry = self._requests.pop(request, None)
        req = entry[1] if entry is not None else request
        req.__exit__()
        # close the busy interval of whichever slot of this role is still 'working' (FIFO not guaranteed,
        # but any open slot is equivalent for aggregate utilisation).
        prefix = f"labor:{role}#"
        for entity_id in sorted(getattr(self.ctx.tracker, "_intervals", {})):
            if not entity_id.startswith(prefix):
                continue
            ivs = self.ctx.tracker._intervals[entity_id]
            if ivs and ivs[-1][2] == "working":
                self.ctx.tracker.track_state(entity_id, self.ctx.now(), "idle")
                break

    # ---- shift boundaries
    def _current_shift(self) -> int:
        """Index of the shift active now (0-based within the daily pattern)."""
        shifts = self.ctx.cfg.labor.shifts
        hour = self.ctx.now() % 24.0
        for i, s in enumerate(shifts):
            if s.start_h <= hour < s.start_h + s.length_h:
                return i
        return max(0, len(shifts) - 1)

    def shift_manager(self) -> Generator[Any, Any, Any]:
        """Generator: at each shift boundary redraw availability, resize capacities (in-progress tasks finish),
        apply overtime rules, emit 'labor_level'."""
        env = self.env
        labor_cfg = self.ctx.cfg.labor
        shifts = labor_cfg.shifts
        if not shifts:
            return
        while True:
            now = env.now
            day = int(now // 24.0) * 24.0
            candidates = sorted({day + s.start_h for s in shifts} | {(day + 24.0) + s.start_h
                                                                     for s in shifts})
            boundary = next((b for b in candidates if b > now + 1e-9), None)
            if boundary is None or boundary > float(self.ctx.cfg.run.horizon_h) + 1e-9:
                return
            yield env.timeout(boundary - now)
            self._roll_shift(labor_cfg.absenteeism_rate)
            self._apply_overtime(labor_cfg, boundary)
            for role in sorted(self.planned):
                self.ctx.emit("labor_level", role=role, shift=self._current_shift(),
                              available=self.available[role], planned=self.planned[role],
                              entity_type="resource", entity_id=f"labor:{role}")

    def _roll_shift(self, absenteeism_rate: float) -> None:
        """Redraw binomial availability per role; resize capacities WITHOUT evicting in-progress holders
        (they finish; new requests block until capacity returns)."""
        for role, res in sorted(self._pools.items()):
            stream = f"labor.{role}.{int(self.env.now // 24.0)}.{self._current_shift()}"
            rng = self.ctx.rng(stream)
            present = int(rng.binomial(self.planned[role], 1.0 - absenteeism_rate))
            self.available[role] = present
            self._set_capacity(res, present, wake_waiters=present > int(res.base_capacity))

    def _apply_overtime(self, labor_cfg: Any, boundary: float) -> None:
        """Overtime rules: while requests wait at a shift start, backfill the absenteeism gap up to
        ``overtime_max_h_per_shift`` extra hours per worker; charge the worker-hours to the KPI."""
        cap_h = float(labor_cfg.overtime_max_h_per_shift)
        if cap_h <= 0:
            return
        for role in sorted(self.planned):
            gap = self.planned[role] - self.available[role]
            if self._pending[role] <= 0 or gap <= 0 or role in self._ot_until:
                continue
            boost = min(gap, self._pending[role])
            res = self._pools[role]
            self._set_capacity(res, int(res.base_capacity) + boost, wake_waiters=True)
            self.overtime_h[role] += boost * cap_h
            self._ot_until[role] = boundary + cap_h
            self.env.process(self._expire_overtime(role))

    def _expire_overtime(self, role: str) -> Generator[Any, Any, Any]:
        """Generator: drop the overtime boost back to shift capacity at its end time."""
        until = self._ot_until.get(role)
        if until is None:
            return
        yield self.env.timeout(max(0.0, until - self.env.now))
        if self._ot_until.get(role) == until:
            self._set_capacity(self._pools[role], self.available[role], wake_waiters=False)
            self._ot_until.pop(role, None)

    def _set_capacity(self, res: Any, capacity: int, wake_waiters: bool) -> None:
        """Resize without eviction: existing holders keep working (in-progress tasks finish, A-16);
        waiters re-check on the next capacity event."""
        res.base_capacity = max(0, capacity)
        # capacity changes are logged (gist 6.1) so KPIs can time-weight overtime (capacity above
        # plan) from the event log alone.
        self.ctx.emit("resource_state", resource_id=f"labor:{res.resource_id}", kind="labor",
                      state="capacity_change", capacity=res.base_capacity, productivity=1.0,
                      entity_type="resource", entity_id=res.resource_id)
        if wake_waiters:
            res._arm_capacity_event()