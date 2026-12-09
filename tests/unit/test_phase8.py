"""Phase 8 tests: data.{ingest,history}, calibration.{fit,tune}, validation.{statistical,historical,replay,
expert_review}, cli calibrate/validate.

All tests are fast: no full simulation runs except the CLI smoke test (tiny config, 2 replications).
"""
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml

# ---------------------------------------------------------------- data.ingest
def _vessel_csv(tmp_path):
    """ISO-timestamp vessel log; t0 = earliest ATB."""
    df = pd.DataFrame({
        "Ship": ["V1", "V2", None],
        "ATB": ["2024-01-01T00:00:00Z", "2024-01-01T12:00:00Z", "2024-01-02T00:00:00Z"],
        "ATD": ["2024-01-01T06:00:00Z", "2024-01-01T18:30:00Z", "2024-01-02T06:00:00Z"],
        "LOA": ["180", "220", "180"],
    })
    path = str(tmp_path / "vessels.csv")
    df.to_csv(path, index=False)
    return path, {"vessel_id": "Ship", "berth_start_h": "ATB", "berth_end_h": "ATD", "loa_m": "LOA"}


def test_ingest_vessel_log_parses_times_and_drops(tmp_path):
    from port_twin.data.ingest import ingest_vessel_log

    path, cmap = _vessel_csv(tmp_path)
    df = ingest_vessel_log(path, cmap)
    assert len(df) == 2  # row without vessel_id dropped
    assert df.attrs["dropped"] == 1
    # t0 = earliest ATB -> second call starts 12 h later
    assert df["berth_start_h"].tolist() == [0.0, 12.0]
    assert df["berth_end_h"].iloc[1] == pytest.approx(18.5)
    assert df["loa_m"].tolist() == ["180", "220"]


def test_ingest_vessel_log_numeric_hours_passthrough(tmp_path):
    from port_twin.data.ingest import ingest_vessel_log

    df = pd.DataFrame({"vid": ["A", "B"], "ata_h": [1.0, 5.0], "atb_h": [2.0, 6.0]})
    path = str(tmp_path / "v.csv")
    df.to_csv(path, index=False)
    out = ingest_vessel_log(path, {"vessel_id": "vid", "berth_start_h": "atb_h"})
    assert out["berth_start_h"].tolist() == [2.0, 6.0]


def test_ingest_gate_log_turnaround(tmp_path):
    from port_twin.data.ingest import ingest_gate_log

    df = pd.DataFrame({"truck": ["T1", "T2", "T3"],
                       "in_h": [1.0, 2.0, None],
                       "out_h": [1.5, None, 4.0],
                       "dir": ["OUT", "IN", "IN"]})
    path = str(tmp_path / "gate.csv")
    df.to_csv(path, index=False)
    out = ingest_gate_log(path, {"truck_id": "truck", "gate_in_h": "in_h",
                                 "gate_out_h": "out_h", "direction": "dir"})
    assert len(out) == 3  # missing optional timestamps do not drop rows
    assert out["turnaround_h"].iloc[0] == pytest.approx(0.5)
    path2 = str(tmp_path / "gate2.csv")
    df.assign(truck=["T1", None, "T3"]).to_csv(path2, index=False)
    out2 = ingest_gate_log(path2, {"truck_id": "truck", "direction": "dir"})
    assert len(out2) == 2 and out2.attrs["dropped"] == 1


def test_ingest_equipment_failures(tmp_path):
    from port_twin.data.ingest import ingest_equipment_failures

    df = pd.DataFrame({"unit": ["QC1", "QC1", "QC2"],
                       "t_fail": [10.0, 40.0, np.nan],
                       "t_fix": [12.0, 45.0, 50.0]})
    path = str(tmp_path / "fails.csv")
    df.to_csv(path, index=False)
    out = ingest_equipment_failures(path, {"equipment_id": "unit", "t_fail": "t_fail",
                                           "t_repaired": "t_fix"})
    assert len(out) == 2  # row with NaN failure time dropped
    assert out.attrs["dropped"] == 1
    assert out["cause"].isna().all()  # cause column filled with None when absent


def test_clean_outliers_rules():
    from port_twin.data.ingest import clean_outliers

    df = pd.DataFrame({"unit": ["A", "A", "A", "B"],
                       "t_h": [1.0, 2.0, 1.5, 3.0],
                       "moves": [10, 20, 20, 5000]})
    clean, rejected = clean_outliers(df, {
        "range": {"moves": [0, 1000]},
        "monotonic": {"unit": "t_h"},
        "dedupe": ["unit", "t_h", "moves"],
    })
    # A's t=1.5 breaks monotonicity; B's 5000 moves out of range
    assert len(clean) == 2
    assert set(rejected["reject_reason"]) <= {"range:moves", "monotonic:unit:t_h"}
    assert len(rejected) == 2


def test_data_quality_report():
    from port_twin.data.ingest import data_quality_report

    df = pd.DataFrame({"t_h": [0.0, 1.0, 2.0, 2.0], "x": [1.0, np.nan, 3.0, 3.0]})
    rep = data_quality_report({"calls": df})
    assert rep["calls"]["n_rows"] == 4
    assert rep["calls"]["time_span_h"] == pytest.approx(2.0)
    assert rep["calls"]["missing_rate"]["x"] == pytest.approx(0.25)
    assert rep["calls"]["duplicate_rows"] == 1


# ---------------------------------------------------------------- data.history
def _history_dir(tmp_path):
    d = tmp_path / "history"
    (d / "samples").mkdir(parents=True)
    spec = {"kpi_targets": {"vessel_wait_mean_h": 5.0},
            "holdout_kpis": {"vessel_wait_mean_h": 5.2},
            "tolerance": {"vessel_wait_mean_h": 0.15},
            "known_disruptions": [{"name": "storm_x", "start_h": 10.0, "duration_h": 20.0,
                                   "observed_kpis": {"peak_queue": 12}}]}
    (d / "history.yaml").write_text(yaml.safe_dump(spec))
    pd.DataFrame({"w": [4.8, 5.1, 5.3, 4.9]}).to_csv(d / "samples" / "vessel_wait_mean_h.csv",
                                                     index=False, header=False)
    return str(d)


def test_load_history(tmp_path):
    from port_twin.data.history import load_history

    ref = load_history(_history_dir(tmp_path))
    assert ref.kpi_targets == {"vessel_wait_mean_h": 5.0}
    assert ref.holdout_kpis == {"vessel_wait_mean_h": 5.2}
    assert ref.tolerance["vessel_wait_mean_h"] == pytest.approx(0.15)
    assert ref.known_disruptions[0]["name"] == "storm_x"
    assert ref.samples["vessel_wait_mean_h"].tolist() == [4.8, 5.1, 5.3, 4.9]


def test_load_history_missing(tmp_path):
    from port_twin.data.history import load_history

    with pytest.raises(FileNotFoundError):
        load_history(str(tmp_path))


def test_split_periods_chronological():
    from port_twin.data.history import split_periods

    df = pd.DataFrame({"t_h": [3.0, 1.0, 2.0, 4.0, 5.0, 0.0], "x": range(6)})
    cal, hold = split_periods(df, holdout_fraction=1 / 3)
    assert cal["t_h"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert hold["t_h"].tolist() == [4.0, 5.0]
    with pytest.raises(ValueError):
        split_periods(df, holdout_fraction=1.0)


# ---------------------------------------------------------------- calibration.fit
def test_fit_distribution_ranks_by_aic():
    from port_twin.calibration.fit import fit_distribution

    rng = np.random.default_rng(7)
    data = rng.exponential(3.0, 500)
    out = fit_distribution(data, ["exponential", "normal", "gamma", "weibull"])
    assert out["best"]["dist"] == "exponential"
    aics = [r["aic"] for r in out["table"]]
    assert aics == sorted(aics)
    assert {"dist", "params", "aic", "ks_stat", "ks_p"} <= set(out["table"][0])
    assert out["best"]["params"].keys() >= {"mean"}  # exponential -> DistSpec mean


def test_fit_distribution_censored_exponential():
    from port_twin.calibration.fit import fit_distribution

    data = np.array([1.0, 2.0, 3.0, 4.0])  # all right-censored: lambda = 4/10
    out = fit_distribution(data, ["exponential:censored"])
    assert out["best"]["params"]["mean"] == pytest.approx(10.0 / 4.0)


def test_fit_config_distributions_writes_overlay(tmp_path):
    from port_twin.calibration.fit import fit_config_distributions

    hist = tmp_path / "history"
    hist.mkdir()
    pd.DataFrame({"wait_h": np.random.default_rng(1).exponential(2.0, 200)}).to_csv(
        hist / "waits.csv", index=False)
    base = tmp_path / "baseline.yaml"
    base.write_text("name: baseline\n")
    mapping = {f"{base}#demand.vessel_delay_h": ("waits.csv", "wait_h", ["exponential", "gamma"])}
    out = fit_config_distributions(str(hist), mapping)
    spec = out[f"{base}#demand.vessel_delay_h"]
    assert spec["dist"] in ("exponential", "gamma")
    overlay = json.loads(json.dumps(out["_overlay_files"][0]))  # path str
    scenario = yaml.safe_load(open(overlay))
    assert scenario["extends"] == "baseline"
    assert scenario["overrides"]["demand.vessel_delay_h"]["dist"] == spec["dist"]


def test_fit_failure_models():
    from port_twin.calibration.fit import fit_failure_models

    rng = np.random.default_rng(3)
    rows = []
    t = 0.0
    for i in range(20):  # exponential TTF ~ 50 h for unit U1
        t += rng.exponential(50.0)
        rows.append({"equipment_id": "U1", "type": "QC", "t_fail": t,
                     "t_repaired": t + rng.normal(5.0, 1.0)})
    df = pd.DataFrame(rows)
    out = fit_failure_models(df)
    qc = out["per_type"]["QC"]
    assert qc["n_failures"] == 20
    assert qc["mtbf_h"]["n"] == 19  # 20 failures -> 19 inter-failure gaps per single unit
    assert qc["mtbf_h"]["mean_h"] == pytest.approx((df["t_fail"].iloc[-1] - df["t_fail"].iloc[0]) / 19)
    lo, hi = qc["mtbf_h"]["ci_h"]
    assert lo < qc["mtbf_h"]["mean_h"] < hi
    # the KS verdict must match a direct recomputation on the same data
    import scipy.stats as st

    ttfs = np.diff(np.sort(df["t_fail"].to_numpy(float)))
    direct = st.kstest(ttfs, "expon", args=(0.0, ttfs.mean()))
    assert qc["exponential_ttf"]["ks_stat"] == pytest.approx(direct.statistic)
    assert qc["exponential_ttf"]["pass"] == (direct.pvalue >= 0.05)
    assert out["overall_pass"] in (True, False)


# ---------------------------------------------------------------- calibration.tune
def test_tune_parameters_crn_and_overlay(tmp_path, monkeypatch):
    import port_twin.experiments.runner as runner

    monkeypatch.chdir(tmp_path)
    from port_twin.calibration.tune import tune_parameters
    from port_twin.config.schema import SimConfig
    from port_twin.data.history import HistoricalReference

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = SimConfig.model_validate(yaml.safe_load(open(os.path.join(root, "configs", "baseline.yaml"))))

    def fake_run_once(c, rep, out_dir=None, scenario_name="baseline"):
        scale = c.demand.volume_scale if isinstance(c.demand.volume_scale, float) else 1.0
        kpis = {"vessel_wait_mean_h": scale}  # target 2.0 -> optimum at volume_scale 2.0
        return type("R", (), {"kpis": kpis})()

    monkeypatch.setattr(runner, "run_once", fake_run_once)
    history = HistoricalReference(
        kpi_targets={"vessel_wait_mean_h": 2.0},
        holdout_kpis={"vessel_wait_mean_h": 99.0},  # must never influence tuning
        tolerance={"vessel_wait_mean_h": 0.15},
    )
    out = tune_parameters(cfg, {"demand.volume_scale": (0.5, 3.0)}, history,
                          ["vessel_wait_mean_h"], budget=60)
    assert out["params"]["demand.volume_scale"] == pytest.approx(2.0, abs=0.2)
    assert out["final_error"] < 0.05
    assert out["trace"] and out["trace"][0][0] == 1
    scenario = yaml.safe_load(open(out["overlay_path"]))
    assert scenario["overrides"]["demand.volume_scale"] == pytest.approx(out["params"]["demand.volume_scale"])


# ---------------------------------------------------------------- validation.statistical
def test_ks_compare_identical_and_shifted():
    from port_twin.validation.statistical import ks_compare

    rng = np.random.default_rng(11)
    a = rng.normal(0, 1, 300)
    same = ks_compare(a, a.copy())
    assert same["ks_stat"] == 0.0 and same["ks_p"] == 1.0
    shifted = ks_compare(a, a + 1.0)  # hist = sim + 1 -> every quantile diff is -1
    assert shifted["ks_stat"] > 0.3
    assert len(shifted["quantile_table"]) == 7
    assert all(row["diff"] == pytest.approx(-1.0, abs=1e-9) for row in shifted["quantile_table"])


def test_within_tolerance_branches():
    from port_twin.validation.statistical import within_tolerance

    ok_ci = within_tolerance(5.0, (4.0, 6.0), 5.5, 0.15)
    assert ok_ci["pass"] and "CI" in ok_ci["reason"]
    ok_rel = within_tolerance(5.0, (6.0, 7.0), 5.5, 0.15)  # |5-5.5|/5.5 = 0.09 <= 0.15
    assert ok_rel["pass"] and "tol" in ok_rel["reason"]
    bad = within_tolerance(5.0, (6.0, 7.0), 10.0, 0.15)
    assert not bad["pass"]
    zero = within_tolerance(5.0, (4.0, 6.0), 0.0, 0.15)
    assert not zero["pass"]


# ---------------------------------------------------------------- validation.historical
def test_validate_baseline_pass_and_fail():
    from port_twin.data.history import HistoricalReference
    from port_twin.validation.historical import validate_baseline

    df = pd.DataFrame({"vessel_wait_mean_h": [5.0, 5.1, 4.9, 5.05, 4.95, 5.02]})
    history = HistoricalReference(holdout_kpis={"vessel_wait_mean_h": 5.0},
                                  tolerance={"vessel_wait_mean_h": 0.15})
    out = validate_baseline(df, history)
    assert out["overall_pass"]
    assert out["vessel_wait_mean_h"]["ks"]["skipped"]

    df_bad = df + 10.0
    out_bad = validate_baseline(df_bad, history)
    assert not out_bad["overall_pass"]
    assert not out_bad["vessel_wait_mean_h"]["tolerance"]["pass"]


def test_validate_baseline_missing_kpi():
    from port_twin.data.history import HistoricalReference
    from port_twin.validation.historical import validate_baseline

    df = pd.DataFrame({"other_kpi": [1.0, 2.0, 3.0]})
    out = validate_baseline(df, HistoricalReference(holdout_kpis={"vessel_wait_mean_h": 5.0}))
    assert not out["overall_pass"]
    assert "missing" in out["vessel_wait_mean_h"]["reason"]


def test_validate_baseline_ks_integration():
    from port_twin.data.history import HistoricalReference
    from port_twin.validation.historical import validate_baseline

    rng = np.random.default_rng(5)
    df = pd.DataFrame({"vessel_wait_mean_h": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0]})
    df.attrs["samples"] = {"vessel_wait_mean_h_samples": rng.normal(5.0, 0.5, 200)}
    history = HistoricalReference(holdout_kpis={"vessel_wait_mean_h": 5.0},
                                  samples={"vessel_wait_mean_h": rng.normal(5.0, 0.5, 200)})
    out = validate_baseline(df, history)
    assert out["overall_pass"] and out["vessel_wait_mean_h"]["ks"]["pass"]


# ---------------------------------------------------------------- validation.replay
def test_replay_disruption_pass(monkeypatch, tmp_path):
    import port_twin.experiments.runner as runner
    from port_twin.config.loader import load_config
    from port_twin.data.history import HistoricalReference
    from port_twin.validation.replay import replay_disruption

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = load_config(os.path.join(root, "configs", "baseline.yaml"))

    def fake_run_once(c, rep, out_dir=None, scenario_name="baseline"):
        return type("R", (), {"kpis": {"peak_queue": 12.0}})()

    monkeypatch.setattr(runner, "run_once", fake_run_once)
    history = HistoricalReference(tolerance={"peak_queue": 0.15})
    out = replay_disruption(cfg, {"name": "storm_x", "start_h": 10.0, "duration_h": 20.0,
                                  "affects": ["gate"], "observed_kpis": {"peak_queue": 12.0}}, history)
    assert out["pass"] and out["window"] == {"start_h": 10.0, "end_h": 30.0}


def test_replay_disruption_from_history_entry(monkeypatch):
    import port_twin.experiments.runner as runner
    from port_twin.config.loader import load_config
    from port_twin.data.history import HistoricalReference
    from port_twin.validation.replay import replay_disruption

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg = load_config(os.path.join(root, "configs", "baseline.yaml"))
    monkeypatch.setattr(runner, "run_once",
                        lambda c, rep, out_dir=None, scenario_name="baseline":
                        type("R", (), {"kpis": {"peak_queue": 30.0}})())
    history = HistoricalReference(
        known_disruptions=[{"name": "storm_x", "start_h": 0.0, "duration_h": 10.0,
                            "affects": ["gate"], "observed_kpis": {"peak_queue": 10.0}}])
    out = replay_disruption(cfg, {"name": "storm_x"}, history)  # observed comes from history entry
    assert not out["pass"]  # 30 vs 10 far outside tolerance
    with pytest.raises(ValueError):
        replay_disruption(cfg, {"name": "unknown", "start_h": 0.0, "duration_h": 1.0}, history)


# ---------------------------------------------------------------- validation.expert_review
def test_generate_review_pack(tmp_path):
    from port_twin.validation.expert_review import generate_review_pack

    df = pd.DataFrame({"vessel_wait_mean_h": [4.9, 5.1, 5.0]})
    validation = {"vessel_wait_mean_h": {"sim_mean": 5.0, "pass": True,
                                         "tolerance": {"pass": True, "observed": 5.2},
                                         "ks": {"pass": True}},
                  "overall_pass": True}
    out = str(tmp_path / "review_pack.md")
    generate_review_pack({"kpis": df, "validation": validation, "config_name": "baseline"},
                         [{"id": "A-15", "statement": "TTF exponential"}], out)
    text = open(out).read()
    assert "## 1. Assumptions" in text and "A-15" in text
    assert "## 2. KPI plausibility" in text and "vessel_wait_mean_h" in text
    assert "## 3. Timeline" in text and "## 4. Sign-off" in text


# ---------------------------------------------------------------- cli wiring
def test_cli_calibrate_fit_only(tmp_path):
    from port_twin.cli import main

    hist = tmp_path / "history"
    hist.mkdir()
    pd.DataFrame({"wait_h": np.random.default_rng(2).exponential(2.0, 100)}).to_csv(
        hist / "waits.csv", index=False)
    (hist / "history.yaml").write_text(yaml.safe_dump(
        {"kpi_targets": {"vessel_wait_mean_h": 5.0}, "holdout_kpis": {}, "tolerance": {}}))
    (hist / "fit_mapping.json").write_text(json.dumps(
        {"configs/baseline.yaml#demand.vessel_delay_h": ["waits.csv", "wait_h", ["exponential"]]}))
    out = str(tmp_path / "out")
    assert main(["calibrate", "--config", "configs/baseline.yaml", "--history", str(hist),
                 "--out", out]) == 0
    summary = json.load(open(os.path.join(out, "calibration_summary.json")))
    assert summary["kpi_targets"] == {"vessel_wait_mean_h": 5.0}
    assert "demand.vessel_delay_h" in summary["fit"]["configs/baseline.yaml#demand.vessel_delay_h"]["dist"] \
        or summary["fit"]["configs/baseline.yaml#demand.vessel_delay_h"]["dist"] == "exponential"


def test_cli_validate_writes_report(tmp_path):
    """Tiny config, 2 replications: validation runs end-to-end; targets intentionally wrong -> exit 1."""
    import shutil

    from port_twin.cli import main

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    shutil.copytree(os.path.join(root, "configs"), tmp_path / "configs")
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        tiny = yaml.safe_load(open("configs/baseline.yaml"))
        tiny["run"].update(horizon_h=12, warmup_h=0, replications=2)
        yaml.safe_dump(tiny, open("configs/tiny.yaml", "w"))
        hist = tmp_path / "history"
        hist.mkdir()
        (hist / "history.yaml").write_text(yaml.safe_dump(
            {"kpi_targets": {}, "holdout_kpis": {"vessel_throughput_teu_per_day": 1e9},
             "tolerance": {"vessel_throughput_teu_per_day": 0.05}}))
        out = str(tmp_path / "out")
        rc = main(["validate", "--config", "configs/tiny.yaml", "--history", str(hist),
                   "--out", out, "--reps", "2"])
        assert rc == 1  # target far off -> validation fails, but pipeline completed
        assert os.path.isfile(os.path.join(out, "validation_report.json"))
        assert os.path.isfile(os.path.join(out, "review_pack.md"))
    finally:
        os.chdir(cwd)