"""One vessel, one berth: exact hand-calculable answer."""
from port_twin.verification.degenerate import one_vessel_one_berth


def test_single_vessel_service_time(baseline_cfg):
    from port_twin.experiments.runner import run_once
    cfg, exp = one_vessel_one_berth(baseline_cfg, moves=100, cranes=1)
    res = run_once(cfg, 0)
    assert abs(res.kpis["vessel_service_mean_h"] - exp["service_h"]) < 1e-6
    assert res.kpis["vessel_wait_mean_h"] == 0
