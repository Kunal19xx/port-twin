"""Queueing-theory verification (gist §7): berth subsystem == M/M/c vs Erlang-C."""
import pytest

from port_twin.verification.queueing import erlang_c, mmc_metrics


def test_erlang_c_known_value():
    assert abs(erlang_c(1, 0.5) - 0.5) < 1e-12  # M/M/1: P(wait)=rho


def test_mm1_formulas():
    m = mmc_metrics(lam=0.5, mu=1.0, c=1)
    assert abs(m["Wq"] - 1.0) < 1e-12 and abs(m["Lq"] - 0.5) < 1e-12


@pytest.mark.slow
@pytest.mark.statistical
@pytest.mark.parametrize("c,rho", [(1, 0.6), (2, 0.7), (3, 0.8)])
def test_sim_berth_matches_mmc(baseline_cfg, c, rho):
    """Mean berth wait over 30 reps within the CI (or 5%) of analytic Wq. Warm-up per MSER-5."""
    import numpy as np
    from port_twin.experiments.replications import run_replications
    from port_twin.verification.degenerate import mmc_berth_config
    mu = 0.1
    cfg = mmc_berth_config(baseline_cfg, lam=rho * c * mu, mu=mu, c=c)
    # n_jobs: ~960 vessels/rep on a 4000 h horizon makes each rep ~4 s; run the 30 reps in
    # parallel (replication-indexed seeds keep CRN pairing and results deterministic).
    df = run_replications(cfg, 30, out_dir="runs/_test_mmc", scenario_name=f"mmc{c}", n_jobs=8)
    exp = mmc_metrics(rho * c * mu, mu, c)["Wq"]
    se = df.vessel_wait_mean_h.std(ddof=1) / np.sqrt(len(df))
    assert abs(df.vessel_wait_mean_h.mean() - exp) < max(2.1 * se, 0.05 * exp)
