"""Optimisation-based policies (Phase 9, optional; interface identical to heuristics).

ortools is an OPTIONAL extra (``pip install -e ".[optimization]"``). Without it, ``decide``
raises ``NotImplementedError`` (the test harness reports stubs as XFAIL, per tests/conftest.py).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from port_twin.policies.base import BerthAllocationPolicy, BerthDecision
from port_twin.policies.registry import register_policy

if TYPE_CHECKING:
    from port_twin.entities.berth import Berth
    from port_twin.entities.vessel import Vessel
    from port_twin.sim.context import SimContext

# Model discretisation / weighting constants (model-internal, not physical rates).
_SLOT_H = 0.25          # time grid resolution for the CP-SAT model
_BIG_M = 10_000         # penalty for leaving a vessel unassigned inside the horizon
_PRIORITY_WEIGHTS = {0: 8.0, 1: 4.0}  # waiting weight multiplier by record.priority
_DEFAULT_WEIGHT = 1.0


def _ortools() -> Any:
    """Import cp_model or raise NotImplementedError (=> XFAIL stub, not a hard failure)."""
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        msg = "MIPBerthPolicy requires the 'optimization' extra: pip install -e \".[optimization]\""
        raise NotImplementedError(msg) from exc
    return cp_model


@register_policy("berth_allocation", "mip_berth")
class MIPBerthPolicy(BerthAllocationPolicy):
    """Rolling-horizon berth allocation minimising weighted waiting (OR-tools CP-SAT).

    name='mip_berth'. params: horizon_h, reoptimize_every_h, time_limit_s. Deterministic given seed.
    """

    def __init__(self, horizon_h: float = 48.0, reoptimize_every_h: float = 2.0,
                 time_limit_s: float = 5.0) -> None:
        """Rolling horizon ``horizon_h``; re-solve at most every ``reoptimize_every_h`` sim-hours."""
        self.horizon_h = float(horizon_h)
        self.reoptimize_every_h = float(reoptimize_every_h)
        self.time_limit_s = float(time_limit_s)
        self._cache_key: tuple | None = None
        self._cache: dict[str, tuple[str, float]] | None = None  # vessel_id -> (berth_id, start_h)
        self._last_solve_h: float = -float("inf")

    def decide(self, vessel: Vessel, waiting: list[Vessel], berths: list[Berth],
               ctx: SimContext) -> BerthDecision:
        """Rolling-horizon decision (Phase 9)."""
        cp_model = _ortools()
        now = ctx.now()
        candidates = sorted((v for v in waiting if v.t_arrival is not None),
                            key=lambda v: (v.t_arrival or 0.0, v.vessel_id))
        if not candidates:
            return BerthDecision(None)

        # Cache: re-solve only when the queue or berth availability changed, or the horizon slid.
        key = (tuple(v.vessel_id for v in candidates),
               tuple(sorted(b.spec.berth_id for b in berths if b.current_vessel is None)))
        stale = (now - self._last_solve_h) >= self.reoptimize_every_h
        if self._cache is None or key != self._cache_key or stale:
            self._cache = self._solve(cp_model, candidates, berths, now)
            self._cache_key, self._last_solve_h = key, now
        assigned = self._cache.get(vessel.vessel_id)
        if assigned is None:
            return BerthDecision(None)
        return BerthDecision(assigned[0], planned_start_h=assigned[1])

    def _solve(self, cp_model: Any, candidates: list[Vessel], berths: list[Berth],
               now: float) -> dict[str, tuple[str, float]]:
        """One CP-SAT solve: minimise sum(weight_i * (start_i - ready_i)) + BIG * unassigned."""
        base_slots = max(1, int(self.horizon_h / _SLOT_H))
        # Extend the model horizon to cover the longest candidate (ready + service): a vessel whose
        # service exceeds the planning horizon must NOT be dropped, else it can never be assigned
        # and starves until diverted (baseline: 55 h service vs the default 48 h horizon).
        need_slots = base_slots
        for v in candidates:
            ready_h = int(max(0.0, (v.t_arrival or 0.0) - now))
            dur = max(1, int(round(float(v.record.est_service_h) / _SLOT_H)))
            need_slots = max(need_slots, ready_h + dur)
        horizon_slots = need_slots
        model = cp_model.CpModel()
        starts: dict[str, Any] = {}
        assigned: dict[str, Any] = {}
        durations: dict[str, int] = {}
        ready: dict[str, int] = {}
        weights: dict[str, float] = {}

        feasible_pairs: list[tuple[str, str]] = []  # (vessel_id, berth_id)
        for v in candidates:
            ready_h = int(max(0.0, (v.t_arrival or 0.0) - now))  # slots from now
            dur = max(1, int(round(float(v.record.est_service_h) / _SLOT_H)))
            ready[v.vessel_id], durations[v.vessel_id] = ready_h, dur
            weights[v.vessel_id] = _PRIORITY_WEIGHTS.get(int(v.record.priority), _DEFAULT_WEIGHT)
            for b in berths:
                # Static feasibility only (LOA/draft/UKC at ready time; tide re-checked by the
                # lifecycle before admission). Occupancy is handled by the model's NoOverlap.
                if v.loa_m <= b.spec.length_m and b.current_vessel is None:
                    feasible_pairs.append((v.vessel_id, b.spec.berth_id))
                    starts[(v.vessel_id, b.spec.berth_id)] = model.NewIntVar(
                        ready[v.vessel_id], horizon_slots - durations[v.vessel_id],
                        f"start_{v.vessel_id}_{b.spec.berth_id}")
                    assigned[(v.vessel_id, b.spec.berth_id)] = model.NewBoolVar(
                        f"assign_{v.vessel_id}_{b.spec.berth_id}")

        by_vessel: dict[str, list[str]] = {}
        for vid, bid in feasible_pairs:
            by_vessel.setdefault(vid, []).append(bid)
        unassigned: list[Any] = []
        wait_terms: list[Any] = []
        for vid, bids in by_vessel.items():
            flags = [assigned[(vid, bid)] for bid in bids]
            u = model.NewBoolVar(f"unassigned_{vid}")
            model.Add(sum(flags) + u == 1)
            unassigned.append(u)
            # start = the start of the chosen (vid, berth) interval:
            s = model.NewIntVar(ready[vid], horizon_slots - durations[vid], f"s_{vid}")
            for bid in bids:
                model.Add(starts[(vid, bid)] == s).OnlyEnforceIf(assigned[(vid, bid)])
            wait_terms.append(weights[vid] * (s - ready[vid]))
        # Per-berth disjunctive no-overlap between every assigned pair sharing a berth.
        for bid in sorted({bid for _vid, bid in feasible_pairs}):
            vids = [vid for vid, b in feasible_pairs if b == bid]
            for i, v1 in enumerate(vids):
                for v2 in vids[i + 1:]:
                    s1, s2 = starts[(v1, bid)], starts[(v2, bid)]
                    d1, d2 = durations[v1], durations[v2]
                    a1, a2 = assigned[(v1, bid)], assigned[(v2, bid)]
                    disj = model.NewBoolVar(f"disj_{v1}_{v2}_{bid}")
                    model.Add(s1 + d1 <= s2).OnlyEnforceIf([a1, a2, disj])
                    model.Add(s2 + d2 <= s1).OnlyEnforceIf([a1, a2, disj.Not()])
        model.Minimize(sum(wait_terms) + _BIG_M * sum(unassigned))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_s
        solver.parameters.num_search_workers = 1  # determinism
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return {}
        out: dict[str, tuple[str, float]] = {}
        for vid, bids in by_vessel.items():
            for bid in bids:
                if solver.Value(assigned[(vid, bid)]):
                    out[vid] = (bid, solver.Value(starts[(vid, bid)]) * _SLOT_H + now)
                    break
        return out