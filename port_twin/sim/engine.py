"""Engine: wires entities, resources, processes. Policies/disruptions enter only via interfaces."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import simpy

from port_twin.config.schema import SimConfig
from port_twin.experiments.manifest import RunManifest, build_manifest
from port_twin.metrics.kpis.base import Window, compute_all
from port_twin.metrics.log import EventLog, StateTracker
from port_twin.policies.registry import build_policies
from port_twin.rng.streams import StreamFactory
from port_twin.sim.context import SimContext

if TYPE_CHECKING:
    import pandas as pd


class TerminalSimulation:
    """Facade: ``TerminalSimulation(cfg, replication).run() -> RunResult``."""

    def __init__(self, cfg: SimConfig, replication: int = 0) -> None:
        """Initialise the simulation shell.

        Create env, StreamFactory(cfg.run.seed, replication), EventLog, StateTracker, PolicyBundle,
        SimContext.
        """
        self.cfg = cfg
        self.replication = replication
        self.env = simpy.Environment()
        self.streams = StreamFactory(cfg.run.seed, replication)
        self.log = EventLog()
        self.tracker = StateTracker()
        self.policies = build_policies(cfg.policies)
        self.manifest: RunManifest = build_manifest(cfg, cfg.name, replication)
        self.ctx: SimContext | None = None
        self._built = False

    def build(self) -> None:
        """Generate demand; build specs, entities, resources, gate lanes, rail tracks, labor.

        Specs come from resources.topology; raises if called twice.
        """
        if self._built:
            msg = "TerminalSimulation.build called twice"
            raise RuntimeError(msg)
        self._built = True
        from port_twin.demand.model import generate_demand
        from port_twin.entities.berth import Berth
        from port_twin.entities.container import Container
        from port_twin.entities.equipment import QuayCrane, ReachStacker, TerminalTruck, YardCrane
        from port_twin.entities.vessel import Vessel
        from port_twin.entities.yard import YardBlock
        from port_twin.resources.registry import ResourceRegistry
        from port_twin.resources.stateful import StatefulResource

        schedule = generate_demand(self.cfg, self.streams)
        data = self._tables(schedule)
        policies = self.policies
        self.ctx = SimContext(self.env, self.cfg, data, policies, self.log, self.tracker, self.streams)
        ctx = self.ctx
        ctx.registry = ResourceRegistry()

        # berths + quay cranes (Phase 3 slice: the rest of the topology is built but idle)
        for spec in data.berths:
            berth = Berth(spec)
            berth.attach(ctx)
            ctx.berths[berth.spec.berth_id] = berth
            ctx.registry.register(berth.resource)
            self.tracker.track_state(berth.spec.berth_id, 0.0, "idle")
            ctx.emit("resource_state", resource_id=berth.spec.berth_id, kind="berth", state="available",
                     capacity=1, productivity=1.0)
        for spec in data.equipment:
            if spec.type == "QC":
                crane = QuayCrane(spec)
                crane.attach(ctx)
                ctx.quay_cranes[crane.equipment_id] = crane
                ctx.registry.register(crane.resource)
                self.tracker.track_state(crane.equipment_id, 0.0, "idle")
                ctx.emit("resource_state", resource_id=crane.equipment_id, kind="qc", state="available",
                         capacity=1, productivity=1.0)

        # yard blocks (rtgs filled BEFORE attach so the pool has capacity) + equipment
        blocks: dict[str, Any] = {}
        for spec in data.yard_blocks:
            block = YardBlock(spec)
            blocks[spec.block_id] = block
            ctx.yard_blocks[spec.block_id] = block
        # RTG entities first (resources must exist before YardBlock.attach registers them).
        rtgs: dict[str, Any] = {}
        for spec in data.equipment:
            if spec.type == "RTG":
                rtg = YardCrane(spec)
                rtgs[spec.equipment_id] = rtg
                block = blocks.get(spec.home)
                if block is not None:
                    block.rtgs.append(rtg)
        for rtg in rtgs.values():
            rtg.attach(ctx)
            self.tracker.track_state(rtg.equipment_id, 0.0, "idle")
            ctx.emit("resource_state", resource_id=rtg.equipment_id, kind="rtg", state="available",
                     capacity=1, productivity=1.0)
        for block in blocks.values():
            block.attach(ctx)  # creates the rtg_pool and registers the (now attached) RTG resources
        for spec in data.equipment:
            if spec.type in ("QC", "RTG"):
                continue  # built above
            if spec.type == "ITV":
                entity: Any = TerminalTruck(spec)
                ctx.itvs[entity.equipment_id] = entity
            else:  # RS
                entity = ReachStacker(spec)
                ctx.reach_stackers[entity.equipment_id] = entity
            entity.attach(ctx)
            ctx.registry.register(entity.resource)
            self.tracker.track_state(entity.equipment_id, 0.0, "idle")
            ctx.emit("resource_state", resource_id=entity.equipment_id, kind=spec.type.lower(),
                     state="available", capacity=1, productivity=1.0)

        # containers (conservation is tracked on these entities; A-09/A-26)
        for record in data.containers:
            ctx.containers[record.container_id] = Container(record)

        # gate lanes + rail track resources
        gate = self.cfg.topology.gate
        ctx.gate_in = StatefulResource(ctx.env, "gate_lanes_in", "gate_lane", gate.lanes_in,
                                       ["gate", "gate_in"], ctx)
        ctx.gate_out = StatefulResource(ctx.env, "gate_lanes_out", "gate_lane", gate.lanes_out,
                                        ["gate", "gate_out"], ctx)
        ctx.rail_tracks = StatefulResource(ctx.env, "rail_track", "track", self.cfg.topology.rail.tracks,
                                           ["rail", "track"], ctx)
        for res, kind in ((ctx.gate_in, "gate_in"), (ctx.gate_out, "gate_out"),
                          (ctx.rail_tracks, "track")):
            self.ctx.registry.register(res)  # selector groups 'gate'/'rail' must resolve (Phase 5)
            self.tracker.track_state(res.resource_id, 0.0, "idle")
            ctx.emit("resource_state", resource_id=res.resource_id, kind=kind, state="available",
                     capacity=res.effective_capacity, productivity=1.0)

        # vessels
        for record in data.vessels:
            vessel = Vessel(record)
            ctx.vessels[vessel.vessel_id] = vessel

        # system resources (selector 'system:<id>' must resolve; constraints compose like any resource)
        for spec in self.cfg.topology.systems:
            sys_res = StatefulResource(ctx.env, f"system:{spec.id}", "system", 1,
                                       ["system", f"system:{spec.id}"], ctx)
            ctx.registry.register(sys_res)
            # 'system:<id>' resolves to the resources this system serves (A-18): an outage must
            # constrain real equipment, not the placeholder. Record before any resolve happens.
            ctx.registry.register_system(spec.id, list(spec.serves))

        # labor pool (A-16): per-role capacity resources + shift manager
        from port_twin.sim.labor import LaborPool

        ctx.labor = LaborPool(ctx)

    def _tables(self, schedule: Any) -> Any:
        """DemandSchedule -> TerminalData (one input type regardless of demand.mode)."""
        from port_twin.data.loader import tables_from_demand

        return tables_from_demand(schedule)

    def start_processes(self) -> None:
        """Register processes.

        Full scope: vessel_lifecycle per vessel; gate arrivals; rail visits; transport dispatcher;
        DisruptionEngine (events, breakdowns, maintenance, weather, common-cause); labor shift manager;
        conservation sampler (health).

        Phase 5: everything except the conservation sampler (queue_sample; Phase 7 aggregate) is live.
        """
        if self.ctx is None:
            msg = "build() must run before start_processes()"
            raise RuntimeError(msg)
        from port_twin.disruptions.engine import DisruptionEngine
        from port_twin.sim.gate_process import gate_arrivals
        from port_twin.sim.rail_process import rail_visits
        from port_twin.sim.transport_process import transport_dispatcher
        from port_twin.sim.vessel_process import vessel_lifecycle

        for vessel in sorted(self.ctx.vessels.values(),
                             key=lambda v: (v.record.actual_eta_h, v.vessel_id)):
            self.env.process(vessel_lifecycle(self.ctx, vessel))
        self.env.process(gate_arrivals(self.ctx))
        self.env.process(rail_visits(self.ctx))
        self.env.process(transport_dispatcher(self.ctx))
        if self.ctx.labor is not None:
            self.env.process(self.ctx.labor.shift_manager())
        # disruptions last: constraints/failures/weather act on everything above (A-18/A-19).
        DisruptionEngine(self.ctx).start()

    def run(self) -> RunResult:
        """Build, start_processes, ``env.run(until=horizon)``; close open intervals.

        KPIs/costs are computed from the event log ONLY (gist §2.5); invariants run in a later phase.
        Returns RunResult.
        """
        import time

        if self.ctx is None:
            self.build()
        self.start_processes()
        t0 = time.perf_counter()
        self.env.run(until=self.cfg.run.horizon_h)
        horizon = float(self.env.now)

        intervals = self.tracker.intervals(horizon)
        events = self.log.to_dataframe()

        warmup = self.cfg.run.warmup_h if self.cfg.run.mode == "steady_state" else 0.0
        window = Window(t0=float(warmup), t1=horizon)
        # importing the KPI modules registers them in KPI_REGISTRY (idempotent)
        from port_twin.metrics.kpis import environment as _kpis_env  # noqa: F401
        from port_twin.metrics.kpis import health as _kpis_health  # noqa: F401
        from port_twin.metrics.kpis import labor as _kpis_labor  # noqa: F401
        from port_twin.metrics.kpis import quay as _kpis_quay  # noqa: F401
        from port_twin.metrics.kpis import throughput as _kpis_throughput  # noqa: F401
        from port_twin.metrics.kpis import vessel as _kpis_vessel  # noqa: F401

        kpis = compute_all(events, intervals, window, self.cfg)

        # Cost model reads the event log / intervals only (gist 2.5); cost_* components sum to total_cost.
        from port_twin.metrics.economics import CostModel

        costs: dict[str, Any] = CostModel(self.cfg.costs).compute(events, intervals, kpis, window)
        from port_twin.verification.invariants import run_all

        violations = run_all(events, intervals, kpis, self.cfg, {})
        health: dict[str, Any] = {
            "conservation_checked": True,
            "invariants_checked": True,
            "invariant_violations": {name: v for name, v in violations.items() if v},
        }

        self.manifest.wall_s = time.perf_counter() - t0
        self.manifest.finished_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return RunResult(events, intervals, kpis, costs, health, self.manifest)


class RunResult:
    """One replication's outputs.

    events/intervals: DataFrames; kpis/costs/health: dicts; manifest: RunManifest.
    """

    events: pd.DataFrame
    intervals: pd.DataFrame
    kpis: dict[str, Any]
    costs: dict[str, Any]
    health: dict[str, Any]
    manifest: RunManifest

    def __init__(self, events: pd.DataFrame, intervals: pd.DataFrame, kpis: dict[str, Any],
                 costs: dict[str, float], health: dict[str, Any], manifest: RunManifest) -> None:
        """Bundle one replication's outputs."""
        self.events = events
        self.intervals = intervals
        self.kpis = kpis
        self.costs = costs
        self.health = health
        self.manifest = manifest