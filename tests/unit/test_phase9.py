"""Phase 9 tests: optimisation.search (CRN coordinate descent), policies/optimization, sync/live.

Fast: tiny configs (short horizon), 1-2 replications, small budgets.
"""
from __future__ import annotations

import os

import pytest
import yaml


@pytest.fixture
def tiny_cfg(baseline_dict):
    """Baseline with a 24 h horizon: one run is ~0.2 s."""
    from port_twin.config.schema import SimConfig

    d = dict(baseline_dict)
    d["run"] = {**d.get("run", {}), "horizon_h": 24, "warmup_h": 0, "replications": 1}
    return SimConfig.model_validate(d)


def test_optimize_continuous_respects_bounds_and_budget(tiny_cfg):
    from port_twin.optimization.search import optimize_configuration

    res = optimize_configuration(tiny_cfg, {"demand.volume_scale": (0.5, 1.5)},
                                 "throughput_teu_per_day", {"vessel_wait_mean_h": 1e6},
                                 budget=5, reps=1)
    assert res["feasible"] is True
    lo, hi = res["overlay"]["demand.volume_scale"], 1.5
    assert 0.5 <= lo <= 1.5
    assert res["evaluations"] <= 5
    assert len(res["history"]) == res["evaluations"]
    # best objective is the minimum over the history
    assert abs(res["objective"] - min(h["objective"] for h in res["history"])) < 1e-12
    assert os.path.isfile(res["overlay_path"])


def test_optimize_integer_snaps(tiny_cfg):
    from port_twin.optimization.search import optimize_configuration

    res = optimize_configuration(tiny_cfg, {"demand.volume_scale": {"type": "integer", "min": 1, "max": 4}},
                                 "throughput_teu_per_day", {}, budget=4, reps=1)
    v = res["overlay"]["demand.volume_scale"]
    assert v == int(v) and 1 <= v <= 4


def test_optimize_reports_infeasible_constraints(tiny_cfg):
    from port_twin.optimization.search import optimize_configuration

    res = optimize_configuration(tiny_cfg, {"demand.volume_scale": (0.8, 1.2)},
                                 "throughput_teu_per_day",
                                 {"vessel_wait_mean_h": {"op": ">=", "limit": 1e9}},
                                 budget=3, reps=1)
    assert res["feasible"] is False
    assert "vessel_wait_mean_h" in res["violations"]


def test_optimize_rejects_unknown_kpi(tiny_cfg):
    from port_twin.optimization.search import optimize_configuration

    with pytest.raises(ValueError, match="not produced by the run"):
        optimize_configuration(tiny_cfg, {"demand.volume_scale": (0.5, 1.5)}, "no_such_kpi", {},
                               budget=1, reps=1)


def test_optimize_rejects_bad_bounds(tiny_cfg):
    from port_twin.optimization.search import optimize_configuration

    with pytest.raises(ValueError, match="min must be < max"):
        optimize_configuration(tiny_cfg, {"demand.volume_scale": (2.0, 1.0)},
                               "throughput_teu_per_day", {}, budget=1, reps=1)


def test_mip_berth_policy_without_ortools():
    """ortools is an optional extra: decide() must raise NotImplementedError (=> XFAIL stub)."""
    from port_twin.policies.optimization import MIPBerthPolicy

    try:
        import ortools  # noqa: F401
        pytest.skip("ortools installed: CP-SAT path exercised elsewhere")
    except ImportError:
        with pytest.raises(NotImplementedError, match="optimization. extra"):
            MIPBerthPolicy().decide(None, [], [], None)  # _ortools() raises before any state access


def test_mip_berth_assigns_vessel_longer_than_horizon():
    """Regression: a vessel whose service time exceeds horizon_h must still be assigned.

    Before the fix the CP-SAT model dropped candidates with ready+dur > horizon, so a 55 h
    service vessel against the default 48 h horizon was never assigned and starved to
    diversion (baseline run: wait_mean 16 h vs fcfs 0.18 h, 2 diversions).
    """
    from types import SimpleNamespace

    from port_twin.policies.optimization import MIPBerthPolicy

    try:
        import ortools  # noqa: F401
    except ImportError:
        pytest.skip("ortools not installed")

    def vessel(vid: str, eta: float, service_h: float, loa: float = 300.0):
        return SimpleNamespace(vessel_id=vid, t_arrival=eta, loa_m=loa,
                               record=SimpleNamespace(est_service_h=service_h, priority=1))

    berth = SimpleNamespace(spec=SimpleNamespace(berth_id="B1", length_m=400.0), current_vessel=None)
    ctx = SimpleNamespace(now=lambda: 0.0)
    # service (60 h) far exceeds the default 48 h horizon: must still get a berth at t=0.
    decision = MIPBerthPolicy().decide(vessel("V1", 0.0, 60.0), [vessel("V1", 0.0, 60.0)], [berth], ctx)
    assert decision.berth_id == "B1"
    assert decision.planned_start_h == 0.0


def test_dashboard_discovers_finished_runs(tmp_path):
    from port_twin.dashboard.app import discover_runs, load_kpis

    rep = tmp_path / "baseline" / "rep_0"
    rep.mkdir(parents=True)
    (rep / "kpis.json").write_text('{"vessel_wait_mean_h": 3.5}')
    (tmp_path / "_scratch" / "rep_0").mkdir(parents=True)
    runs = discover_runs(str(tmp_path))
    assert runs == {"baseline": [str(rep)]}
    assert load_kpis(str(rep))["vessel_wait_mean_h"] == 3.5


def test_snapshot_adapter_rejects_unknown_keys(tmp_path):
    from port_twin.sync.live import StateSnapshotAdapter

    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"teleportation": True}))
    with pytest.raises(ValueError, match="unknown keys"):
        StateSnapshotAdapter(str(path)).read_snapshot()


def test_initialize_from_snapshot_defers_dynamic_state(tiny_cfg):
    from port_twin.sim.engine import TerminalSimulation
    from port_twin.sync.live import initialize_from_snapshot

    sim = TerminalSimulation(tiny_cfg, replication=0)
    sim.build()
    with pytest.raises(ValueError, match="not supported yet"):
        initialize_from_snapshot(sim, {"berth_occupancy": {"B1": "V001"}})
    with pytest.raises(RuntimeError, match="build"):
        initialize_from_snapshot(TerminalSimulation(tiny_cfg, 1), {})


def test_initialize_from_snapshot_resyncs_eta(tiny_cfg):
    from port_twin.sim.engine import TerminalSimulation
    from port_twin.sync.live import initialize_from_snapshot

    sim = TerminalSimulation(tiny_cfg, replication=0)
    sim.build()
    known = sorted(sim.ctx.vessels)[0]
    v = sim.ctx.vessels[known]
    original_eta = v.record.actual_eta_h
    initialize_from_snapshot(sim, {"as_of_h": 2.0,
                                   "vessels_at_anchor": [{"vessel_id": known, "eta_h": 10.0}]})
    assert v.record.actual_eta_h == 8.0  # eta_h - as_of_h
    assert original_eta >= 0.0
    assert sim._snapshot_applied["as_of_h"] == 2.0
    # unknown ids are ignored, not fatal
    initialize_from_snapshot(sim, {"as_of_h": 0.0,
                                   "vessels_at_anchor": [{"vessel_id": "V999", "eta_h": 5.0}]})


def test_snapshot_adapter_reads_yaml(tmp_path):
    from port_twin.sync.live import StateSnapshotAdapter

    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    (snap_dir / "snapshot.yaml").write_text(yaml.safe_dump({
        "as_of_h": 12.0,
        "berth_occupancy": {"B1": "V001"},
        "vessels_at_anchor": [{"vessel_id": "V002", "eta_h": 13.5}],
    }))
    adapter = StateSnapshotAdapter(str(snap_dir / "snapshot.yaml"))
    snap = adapter.read_snapshot()
    assert snap["as_of_h"] == 12.0
    assert snap["berth_occupancy"]["B1"] == "V001"


def test_initialize_from_snapshot_warms_state(tiny_cfg):
    from port_twin.sim.engine import TerminalSimulation
    from port_twin.sync.live import initialize_from_snapshot

    sim = TerminalSimulation(tiny_cfg, replication=0)
    sim.build()
    snap = {"as_of_h": 0.0}
    initialize_from_snapshot(sim, snap)  # must not raise; empty snapshot => no-op warm start
    assert sim._snapshot_applied == {"as_of_h": 0.0}