"""Reproducibility by construction + common random numbers."""
import pytest


def _run(cfg, rep=0):
    from port_twin.experiments.runner import run_once
    return run_once(cfg, rep)


def test_same_seed_identical_events_and_kpis(baseline_cfg):
    a, b = _run(baseline_cfg), _run(baseline_cfg)
    assert a.events.equals(b.events) and a.kpis == b.kpis


def test_adding_berth_keeps_demand_draws(baseline_cfg):
    """CRN: vessel arrival times/classes identical between baseline and +1 berth."""
    from port_twin.config.overlay import apply_overrides
    from port_twin.config.schema import SimConfig
    d = apply_overrides(baseline_cfg.model_dump(), {"topology.berths.append": {
        "id": "B5", "length_m": 400, "depth_m": 16, "cranes": 3, "x_m": 1680}})
    a, b = _run(baseline_cfg), _run(SimConfig.model_validate(d))
    cols = ["entity_id", "t"]
    va = a.events[a.events.event_type == "vessel_arrival"][cols].reset_index(drop=True)
    vb = b.events[b.events.event_type == "vessel_arrival"][cols].reset_index(drop=True)
    assert va.equals(vb)


def test_volume_scale_thinning_is_nested(baseline_cfg):
    """Vessels at scale 0.8 are a subset of vessels at scale 1.0 (same u_k thinning)."""
    from port_twin.demand.model import generate_demand
    from port_twin.rng.streams import StreamFactory
    lo, hi = baseline_cfg.model_copy(deep=True), baseline_cfg.model_copy(deep=True)
    lo.demand.volume_scale = 0.8
    s_lo = set(generate_demand(lo, StreamFactory(1)).vessels.vessel_id)
    s_hi = set(generate_demand(hi, StreamFactory(1)).vessels.vessel_id)
    assert s_lo <= s_hi


def test_regression_baseline_kpis_snapshot(baseline_cfg):
    """Within tolerance of tests/regression/baseline_kpis.json (regenerate deliberately; review diff)."""
    import json, os
    snap = json.load(open(os.path.join(os.path.dirname(__file__), "baseline_kpis.json")))
    from port_twin.experiments.replications import run_replications
    df = run_replications(baseline_cfg, 10, "runs/_reg", "baseline")
    for k, (v, tol) in snap.items():
        assert abs(df[k].mean() - v) <= tol * abs(v), k
