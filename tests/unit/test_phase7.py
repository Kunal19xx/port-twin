"""Phase 7 tests: analysis.{warmup,convergence}, experiments.{cache,reporting,sensitivity,analysis_modes}, cli.main.

Run-heavy tests use a tiny config (24 h horizon, 1 replication) in a session-scoped working directory.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """Session-wide cwd with the repo configs copied in (fast sim runs land in runs/ there)."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cwd = os.getcwd()
    d = tmp_path_factory.mktemp("phase7")
    import shutil

    shutil.copytree(os.path.join(root, "configs"), d / "configs")
    os.chdir(d)
    yield d
    os.chdir(cwd)


@pytest.fixture(scope="module")
def tiny_cfg(workdir):
    """Baseline with 24 h horizon, no warm-up, 1 replication (fast)."""
    from port_twin.config.schema import SimConfig

    raw = yaml.safe_load(open("configs/baseline.yaml"))
    raw["run"].update(horizon_h=24, warmup_h=0, replications=1)
    return SimConfig.model_validate(raw)


# ---------------------------------------------------------------- analysis.convergence
def test_relative_half_width_matches_scipy():
    from scipy import stats

    from port_twin.analysis.convergence import relative_half_width

    v = np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95, 1.0, 1.1])
    n = len(v)
    expected = stats.t.ppf(0.975, n - 1) * np.std(v, ddof=1) / np.sqrt(n) / np.mean(v)
    assert relative_half_width(v) == pytest.approx(expected)
    assert np.isnan(relative_half_width([1.0]))
    assert relative_half_width(np.array([-1.0, 1.0, -0.5, 0.5])) == pytest.approx(
        relative_half_width(np.array([1.0, -1.0, 0.5, -0.5])))  # |mean|-based


def test_required_replications():
    from port_twin.analysis.convergence import required_replications

    pilot = np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95, 1.0, 1.1])
    n = required_replications(pilot, target_rel_hw=0.1)
    assert n >= 8
    tighter = required_replications(pilot, target_rel_hw=0.01)
    assert tighter > n
    assert required_replications(np.array([2.0, 2.0, 2.0])) == 1  # zero variance
    with pytest.raises(ValueError):
        required_replications(np.array([1.0]))
    with pytest.raises(ValueError):
        required_replications(np.array([1.0, 2.0]), target_rel_hw=0.0)


# ---------------------------------------------------------------- analysis.warmup
def test_mser5_detects_transient_and_stationary():
    from port_twin.analysis.warmup import mser5_truncation

    rng = np.random.default_rng(0)
    biased = np.concatenate([np.full(50, 10.0), rng.normal(0, 1, 500)])
    d = mser5_truncation(biased)
    assert 30 <= d <= 150  # heuristic: past the transient, well before the end
    station = np.concatenate([rng.normal(0, 1, 200) for _ in range(2)])
    assert mser5_truncation(station) <= 10
    assert mser5_truncation(np.array([])) == 0


def test_welch_curve():
    from port_twin.analysis.warmup import welch_curve

    curve = welch_curve([[1.0, 2, 3, 4, 5], [2.0, 2, 2, 2, 2]], window=3)
    assert len(curve) == 5
    const = welch_curve([[3.0] * 20, [3.0] * 20], window=4)
    assert np.allclose(const, 3.0)
    assert len(welch_curve([], window=3)) == 0
    with pytest.raises(ValueError):
        welch_curve([[1.0]], window=0)


# ---------------------------------------------------------------- experiments.cache
def test_cache_path_and_hit(tmp_path):
    from port_twin.experiments.cache import cache_path, is_cached

    root = str(tmp_path)
    p = cache_path(root, "abcdef123456", 7)
    assert p.endswith(os.path.join("ab", "abcdef123456", "rep_7"))
    assert not is_cached(root, "abcdef123456", 7, "commit1")
    os.makedirs(p)
    with open(os.path.join(p, "kpis.json"), "w") as fh:
        fh.write("{}")
    assert not is_cached(root, "abcdef123456", 7, "commit1")  # no manifest yet
    with open(os.path.join(p, "manifest.json"), "w") as fh:
        json.dump({"code_commit": "commit1"}, fh)
    assert is_cached(root, "abcdef123456", 7, "commit1")
    assert not is_cached(root, "abcdef123456", 7, "commit2")  # different commit => invalidate
    assert not is_cached(root, "abcdef123456", 8, "commit1")  # other replication


# ---------------------------------------------------------------- experiments.reporting
def _paired_fixture():
    from port_twin.experiments.compare import bottleneck_analysis, compare_to_baseline

    base = pd.DataFrame({"replication": range(4), "qc_moves_total": [10.0, 12, 11, 13],
                         "qc_utilization_mean": [0.2, 0.25, 0.22, 0.24]})
    scn = base.copy()
    scn["qc_moves_total"] = base.qc_moves_total + 2
    results = {"baseline": base, "s1": scn}
    return compare_to_baseline(results), bottleneck_analysis(results)


def test_write_report_markdown(tmp_path):
    from port_twin.experiments.reporting import write_report

    paired, btl = _paired_fixture()
    out = tmp_path / "report.md"
    write_report({"paired": paired, "bottleneck": btl},
                 [("demand.volume_scale", 1.0, 1.25)], ["A-21", "A-99"],
                 {"conservation_checked": True, "invariants_checked": True,
                  "invariant_violations": {}}, str(out))
    text = out.read_text()
    assert "NOT VALIDATED" in text
    assert "A-21" in text and "CRN" in text  # resolved from docs/ASSUMPTIONS.md
    assert "unknown assumption ID" in text  # A-99 is not a real ID
    assert "demand.volume_scale" in text and "1.25" in text
    assert "s1" in text and "invariant violations: none" in text


def test_write_report_banner_and_manifest(tmp_path):
    from port_twin.experiments.reporting import write_report

    paired, _ = _paired_fixture()
    out_html = tmp_path / "report.html"
    health = {"conservation_checked": True, "invariants_checked": True,
              "invariant_violations": {"berth_exclusivity": "2 overlaps"},
              "manifest": {"config_hash": "abc", "code_commit": "deadbeef", "seed": 42}}
    write_report(paired, [], [], health, str(out_html))
    text = out_html.read_text()
    assert "<html>" in text and "deadbeef" in text and "berth_exclusivity" in text
    # attached calibration report flips the banner
    calib = tmp_path / "calib.json"
    calib.write_text("{}")
    out2 = tmp_path / "report2.md"
    write_report(paired, [], [], {**health, "calibration_report": str(calib)}, str(out2))
    assert "VALIDATED —" in out2.read_text() and "NOT VALIDATED" not in out2.read_text()


def test_gantt_timeline(tmp_path):
    from port_twin.experiments.reporting import gantt_timeline

    intervals = pd.DataFrame([("B1", "occupied", "", "", 0.0, 5.0), ("B1", "idle", "", "", 5.0, 10.0),
                              ("B2", "occupied", "", "", 2.0, 8.0)],
                             columns=["entity_id", "state", "reason", "cause", "t0", "t1"])
    events = pd.DataFrame({"event_type": ["vessel_arrival"], "t": [1.0]})
    out = tmp_path / "gantt.png"
    gantt_timeline(events, intervals, str(out))
    assert out.is_file() and out.stat().st_size > 0


# ---------------------------------------------------------------- experiments.sensitivity
def test_one_at_a_time_and_tornado(workdir, tiny_cfg):
    from port_twin.experiments.sensitivity import one_at_a_time, tornado_plot

    df = one_at_a_time(tiny_cfg, {"demand.volume_scale": 1.0}, "qc_moves_total", reps=1, delta=0.5)
    assert len(df) == 1
    row = df.iloc[0]
    assert row.swing == pytest.approx(row.high - row.low)
    assert np.isfinite(row.base_mean)
    out = "tornado_oat.png"
    tornado_plot(df, out)
    assert os.path.isfile(out)


def test_sobol_indices_structure(workdir, tiny_cfg):
    from port_twin.experiments.sensitivity import sobol_indices

    df = sobol_indices(tiny_cfg, {"demand.volume_scale": {"min": 0.5, "max": 2.0}},
                       "qc_moves_total", n_samples=2, reps=1)
    assert list(df.columns) == ["parameter", "S1", "ST"]
    assert df.parameter.tolist() == ["demand.volume_scale"]


# ---------------------------------------------------------------- experiments.analysis_modes
def test_stress_test_endpoint_crossing(workdir, tiny_cfg):
    from port_twin.experiments.analysis_modes import stress_test

    r = stress_test(tiny_cfg, "qc_moves_total", threshold=10.0, lo=0.5, hi=2.0, reps=1, tol=0.3)
    assert r["breaking_scale"] == 0.5  # even the lo endpoint crosses (any demand produces moves)
    assert r["evaluations"] == 2


def test_break_even_search(workdir, tiny_cfg):
    from port_twin.experiments.analysis_modes import break_even_search

    r = break_even_search(tiny_cfg, "topology.berths[id=B1].cranes", "qc_utilization_mean",
                          1e9, lo=2, hi=4, reps=1)
    assert r["value"] == 2  # decreasing direction; target trivially met at lo
    assert r["direction"] == "decreasing"


def test_monte_carlo_risk(workdir, tiny_cfg):
    from port_twin.experiments.analysis_modes import monte_carlo_risk

    templates = [
        {"name": "always", "type": "custom", "start_h": {"dist": "uniform", "min": 1.0, "max": 5.0},
         "duration": {"dist": "uniform", "min": 2.0, "max": 6.0}, "probability": 1.0,
         "actions": [{"action": "slow_down", "target": "berths", "productivity_factor": 0.7}]},
        {"name": "never", "type": "custom", "start_h": 1.0, "duration": 2.0, "probability": 0.0,
         "actions": [{"action": "close", "target": "berths"}]},
    ]
    df = monte_carlo_risk(tiny_cfg, templates, n_runs=2, kpi="qc_moves_total")
    assert len(df) == 2 and {"run", "kpi", "loss"} <= set(df.columns)
    assert np.isfinite(df.attrs["var95"]) and np.isfinite(df.attrs["cvar95"])
    assert df.attrs["cvar95"] >= df.attrs["var95"]


# ---------------------------------------------------------------- cli.main
def test_cli_validate_and_errors(tmp_path):
    from port_twin.cli import main

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    baseline = os.path.join(root, "configs", "baseline.yaml")
    assert main(["validate-config", "--config", baseline]) == 0
    assert main(["validate-config", "--config", baseline, "--scenario", "no_such.yaml"]) == 2


def test_cli_calibrate_requires_history(tmp_path):
    from port_twin.cli import main

    # Phase 8: calibrate is implemented; without --history it fails via SystemExit(2)
    with pytest.raises(SystemExit) as exc:
        main(["calibrate", "--config", "whatever.yaml"])
    assert exc.value.code == 2


def test_cli_run_writes_csv(tmp_path, workdir):
    from port_twin.cli import main

    raw = yaml.safe_load(open("configs/baseline.yaml"))
    raw["run"].update(horizon_h=12, warmup_h=0, replications=1)
    tiny = tmp_path / "tiny.yaml"
    yaml.safe_dump(raw, open(tiny, "w"))
    out = str(tmp_path / "out")
    assert main(["run", "--config", str(tiny), "--reps", "1", "--out", out]) == 0
    csv_path = os.path.join(out, "baseline", "replications.csv")
    assert os.path.isfile(csv_path)
    df = pd.read_csv(csv_path)
    assert len(df) == 1 and "qc_moves_total" in df.columns