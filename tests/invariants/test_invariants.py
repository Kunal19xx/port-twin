"""Invariants must hold on a full baseline run (short horizon)."""
import pytest


@pytest.fixture(scope="module")
def short_run(baseline_dict):
    from port_twin.experiments.runner import run_once
    from port_twin.config.schema import SimConfig
    cfg = SimConfig.model_validate(baseline_dict); cfg.run.horizon_h = 120
    return cfg, run_once(cfg, 0)


def test_all_invariants_clean(short_run):
    from port_twin.verification.invariants import run_all
    cfg, r = short_run
    assert all(not v for v in run_all(r.events, r.intervals, r.kpis, cfg, r.manifest).values())


def test_berth_exclusive_and_time_order(short_run):
    from port_twin.verification.invariants import check_berth_exclusivity, check_vessel_time_order
    _, r = short_run
    assert check_berth_exclusivity(r.events, r.intervals) == [] and check_vessel_time_order(r.events) == []


def test_utilizations_in_unit_interval(short_run):
    from port_twin.verification.invariants import check_utilization_bounds
    assert check_utilization_bounds(short_run[1].kpis) == []


def test_cost_components_sum(short_run):
    c = short_run[1].costs
    parts = [v for k, v in c.items() if k.startswith("cost_")]
    assert abs(c["total_cost"] - sum(parts)) < 1e-6


def test_yard_capacity_never_exceeded(short_run):
    """Occupancy peak per block must stay within capacity (yard_occupancy peak fraction <= 1)."""
    from port_twin.metrics.kpis.base import Window
    from port_twin.metrics.kpis.yard import yard_occupancy
    cfg, r = short_run
    w = Window(cfg.run.warmup_h, cfg.run.horizon_h)
    occ = yard_occupancy(r.events, r.intervals, w)
    eps = 1e-6
    for bid, stats in occ["per_block"].items():
        assert stats["peak"] <= 1.0 + eps, f"block {bid} peak occupancy {stats['peak']} exceeds capacity"
