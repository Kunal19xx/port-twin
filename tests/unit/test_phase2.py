"""Phase 2: registry, topology, event log, demand generation, data loading."""
import pytest
import simpy

from port_twin.data.loader import load_dataset
from port_twin.demand.model import generate_demand
from port_twin.metrics.events import EVENT_FIELDS, validate_event
from port_twin.metrics.log import EventLog, StateTracker
from port_twin.resources.registry import ResourceRegistry
from port_twin.resources.stateful import Constraint, StatefulResource
from port_twin.resources.topology import (
    build_berth_specs,
    build_equipment_specs,
    build_yard_specs,
    distance_matrix,
)
from port_twin.rng.streams import StreamFactory


def _res(env, rid, kind, cap, tags):
    return StatefulResource(env, rid, kind, cap, tags, ctx=None)


class TestRegistry:
    def test_exact_id_and_group(self):
        env = simpy.Environment()
        reg = ResourceRegistry()
        reg.register(_res(env, "QC1", "qc", 1, ["qc", "berths"]))
        reg.register(_res(env, "B1", "berth", 1, ["berth", "berths", "B1"]))
        assert [r.resource_id for r in reg.resolve("QC1")] == ["QC1"]
        ids = {r.resource_id for r in reg.resolve("berths")}
        assert ids == {"QC1", "B1"}

    def test_kind_wildcard_and_union(self):
        env = simpy.Environment()
        reg = ResourceRegistry()
        reg.register(_res(env, "QC1", "qc", 1, ["qc"]))
        reg.register(_res(env, "QC2", "qc", 1, ["qc"]))
        reg.register(_res(env, "ITV1", "itv", 1, ["itv"]))
        assert {r.resource_id for r in reg.resolve("qc:*")} == {"QC1", "QC2"}
        assert {r.resource_id for r in reg.resolve("qc:*|itv:*")} == {"QC1", "QC2", "ITV1"}

    def test_duplicate_and_unmatched(self):
        env = simpy.Environment()
        reg = ResourceRegistry()
        reg.register(_res(env, "QC1", "qc", 1, ["qc"]))
        with pytest.raises(ValueError):
            reg.register(_res(env, "QC1", "qc", 1, ["qc"]))
        with pytest.raises(KeyError):
            reg.resolve("nope:*")


class TestTopology:
    def test_specs_and_distances(self, baseline_cfg):
        berths = build_berth_specs(baseline_cfg)
        assert len(berths) == len(baseline_cfg.topology.berths)
        blocks = build_yard_specs(baseline_cfg)
        assert all(b.capacity_teu == b.bays * b.rows * b.tiers for b in blocks)
        eq = build_equipment_specs(baseline_cfg)
        qc_ids = [e.equipment_id for e in eq if e.type == "QC"]
        assert qc_ids == [f"QC{i}" for i in range(1, len(qc_ids) + 1)]
        dm = distance_matrix(baseline_cfg)
        b0, blk0 = berths[0].berth_id, blocks[0].block_id
        assert dm[(b0, blk0)] == dm[(blk0, b0)]
        assert dm[(b0, blk0)] >= baseline_cfg.topology.detour_factor * (
            abs(berths[0].x_position_m - blocks[0].x_position_m))


class TestEventLog:
    def test_append_order_and_monotone(self):
        log = EventLog()
        log.record(1.0, "resource_state", resource_id="QC1", kind="qc", state="available",
                   capacity=1, productivity=1.0)
        log.record(2.0, "service_start", berth_id="B1", cranes=2)
        df = log.to_dataframe()
        assert list(df.t) == [1.0, 2.0]
        with pytest.raises(ValueError):
            log.record(1.5, "service_end", berth_id="B1")

    def test_parquet_roundtrip(self, tmp_path):
        log = EventLog()
        log.manifest = {"seed": 42}
        log.record(0.5, "vessel_arrival", entity_id="V1", vessel_class="feeder",
                   scheduled_eta_h=0.0, actual_eta_h=0.5, priority=2)
        p = str(tmp_path / "events.parquet")
        log.to_parquet(p)
        df = EventLog.from_parquet(p)
        assert df.event_type.iloc[0] == "vessel_arrival" and df.entity_id.iloc[0] == "V1"

    def test_state_tracker_intervals(self):
        tr = StateTracker()
        tr.track_state("QC1", 0.0, "available")
        tr.track_state("QC1", 3.0, "down", reason="breakdown", cause="breakdown")
        tr.track_state("QC1", 5.0, "available")
        iv = tr.intervals(until=8.0)
        assert list(iv.t1) == [3.0, 5.0, 8.0]
        assert list(iv.state) == ["available", "down", "available"]


class TestEventSchema:
    def test_missing_and_extra(self):
        validate_event("qc_move", {"crane_id": "QC1", "vessel_id": "V1", "container_id": "C1",
                                   "move_type": "discharge", "teu": 1})
        with pytest.raises(ValueError):
            validate_event("qc_move", {"crane_id": "QC1"})
        with pytest.raises(ValueError):
            validate_event("qc_move", {"crane_id": "QC1", "vessel_id": "V1", "container_id": "C1",
                                       "move_type": "discharge", "teu": 1, "bogus": 2})
        with pytest.raises(ValueError):
            validate_event("no_such_event", {})
        from port_twin.metrics.events import EventType

        assert set(EVENT_FIELDS) == {e.value for e in EventType}


class TestDemand:
    def test_generate_demand_consistent(self, baseline_cfg):
        baseline_cfg.run.horizon_h = 120.0
        baseline_cfg.demand.vessel_interarrival_h = 6.0
        s = generate_demand(baseline_cfg, StreamFactory(1))
        assert len(s.vessels) > 5
        imp = s.containers[s.containers.flow == "import"].groupby("vessel_id").size()
        assert imp.to_dict() == s.vessels.set_index("vessel_id").discharge_moves.to_dict()
        assert (s.containers.hold_release_h >= s.containers.ready_h).all()
        rail = s.containers[s.containers.inland_mode == "rail"]
        assert rail.train_id.isin(set(s.trains.train_id) | {""}).all()

    def test_thinning_is_nested(self, baseline_cfg):
        baseline_cfg.run.horizon_h = 240.0
        baseline_cfg.demand.vessel_interarrival_h = 4.0
        hi = generate_demand(baseline_cfg, StreamFactory(7))
        lo_cfg = baseline_cfg.model_copy(deep=True)
        lo_cfg.demand.volume_scale = 0.6
        lo = generate_demand(lo_cfg, StreamFactory(7))
        base_hi = {v.split("~")[0] for v in hi.vessels.vessel_id}
        base_lo = {v.split("~")[0] for v in lo.vessels.vessel_id}
        assert base_lo <= base_hi

    def test_stateful_preempt_and_wait(self, baseline_cfg):
        """Constraint DOWN preempts holders; waiters block until removal (A-18/A-19)."""
        env = simpy.Environment()
        r = StatefulResource(env, "B1", "berth", 1, ["berths"], ctx=None)
        order = []

        def worker():
            while True:
                try:
                    with r.request() as admitted:
                        yield admitted
                        order.append(("start", env.now))
                        yield env.timeout(10)
                        order.append(("end", env.now))
                        return
                except simpy.exceptions.Interrupt:
                    order.append(("preempted", env.now))

        env.process(worker())
        env.run(until=1)
        assert order[0] == ("start", 0.0)
        r.add_constraint(Constraint("cyclone", "weather", 0.0))
        env.run(until=10)
        assert ("preempted", 1.0) in order  # interrupted when constraint added at t=1
        r.remove_constraint("cyclone")
        env.run(until=100)
        assert order[-1][0] == "end" and order[-1][1] >= 10


def test_load_dataset_raw():
    import os

    d = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
    if not os.path.exists(d):
        pytest.skip("data/raw not generated")
    data = load_dataset(d)
    assert len(data.vessels) > 0 and data.weather