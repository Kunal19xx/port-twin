"""Unit tests for the Phase-4 KPI modules (yard, transport, gate, rail)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from port_twin.metrics.kpis.base import Window
from port_twin.metrics.kpis.gate import gate_kpis
from port_twin.metrics.kpis.rail import rail_kpis
from port_twin.metrics.kpis.transport import itv_kpis
from port_twin.metrics.kpis.yard import dwell_times, rehandles_and_rtg, yard_occupancy

W = Window(0.0, 24.0)


def _ev(rows: list[dict]) -> pd.DataFrame:
    base = {"t": 0.0, "entity_id": "X", "run_id": "", "index": 0, "scenario": "baseline"}
    out = []
    for i, r in enumerate(rows):
        out.append({**base, "index": i, **r, "event_type": r["event_type"]})
    return pd.DataFrame(out)


class TestYardKpis:
    def test_empty_events_all_nan(self):
        occ = yard_occupancy(pd.DataFrame(), pd.DataFrame(), W)
        assert occ["per_block"] == {} and occ["yard_blocked"] == 0.0
        dwell = dwell_times(pd.DataFrame(), pd.DataFrame(), W)
        assert np.isnan(dwell["mean_h"]) and dwell["n_censored"] == 0

    def test_occupancy_time_weighted(self):
        ev = _ev([{"event_type": "yard_in", "entity_id": "C1", "block_id": "Y1", "teu": 100.0,
                   "capacity_teu": 200.0, "t": 0.0},
                  {"event_type": "yard_out", "entity_id": "C1", "block_id": "Y1", "teu": 100.0,
                   "t": 12.0}])
        occ = yard_occupancy(ev, pd.DataFrame(), W)
        assert occ["per_block"]["Y1"]["mean"] == pytest.approx(0.25)  # 100 TEU for half of 24 h
        assert occ["per_block"]["Y1"]["peak"] == pytest.approx(0.5)

    def test_dwell_mean_p95_and_censoring(self):
        ev = _ev([{"event_type": "yard_in", "entity_id": "C1", "container_id": "C1", "t": 1.0},
                  {"event_type": "yard_out", "entity_id": "C1", "container_id": "C1", "t": 5.0},
                  {"event_type": "yard_in", "entity_id": "C2", "container_id": "C2", "t": 2.0}])  # censored: no yard_out
        d = dwell_times(ev, pd.DataFrame(), W)
        assert d["mean_h"] == pytest.approx(4.0)
        assert d["n_censored"] == 1

    def test_dwell_groupings_with_meta(self):
        ev = _ev([{"event_type": "yard_in", "entity_id": "C1", "container_id": "C1", "t": 0.0},
                  {"event_type": "yard_out", "entity_id": "C1", "container_id": "C1", "t": 6.0},
                  {"event_type": "yard_in", "entity_id": "C2", "container_id": "C2", "t": 0.0},
                  {"event_type": "yard_out", "entity_id": "C2", "container_id": "C2", "t": 2.0}])
        meta = pd.DataFrame([{"container_id": "C1", "flow": "import", "cargo_type": "dry"},
                             {"container_id": "C2", "flow": "export", "cargo_type": "reefer"}])
        d = dwell_times(ev, pd.DataFrame(), W, meta)
        assert d["by_flow"]["import"]["mean_h"] == pytest.approx(6.0)
        assert d["by_cargo"]["reefer"]["mean_h"] == pytest.approx(2.0)

    def test_rehandles_and_rtg(self):
        iv = pd.DataFrame([{"entity_id": "RTG1", "state": "working", "cause": "", "t0": 0.0, "t1": 6.0},
                           {"entity_id": "ITV1", "state": "working", "cause": "", "t0": 0.0, "t1": 24.0}])
        ev = _ev([{"event_type": "rehandle", "t": 1.0}, {"event_type": "yard_in", "t": 2.0},
                  {"event_type": "yard_out", "t": 3.0}])
        r = rehandles_and_rtg(ev, iv, W)
        assert r["shuffle_ratio"] == pytest.approx(0.5)
        assert r["rtg_utilization"] == pytest.approx(0.25)
        assert np.isnan(r["reefer_slot_utilization"])


class TestTransportKpis:
    def test_empty(self):
        k = itv_kpis(pd.DataFrame(), pd.DataFrame(), W)
        assert k["n_jobs"] == 0 and np.isnan(k["empty_ratio"])

    def test_empty_ratio_and_wait(self):
        ev = _ev([{"event_type": "itv_job", "t": 1.0, "empty_m": 100.0, "loaded_m": 300.0,
                   "wait_h": 2.0, "lateness_h": 0.0, "distance_m": 400.0},
                  {"event_type": "itv_job", "t": 2.0, "empty_m": 300.0, "loaded_m": 100.0,
                   "wait_h": 4.0, "lateness_h": 1.0, "distance_m": 600.0}])
        iv = pd.DataFrame([{"entity_id": "ITV1", "state": "working", "cause": "", "t0": 0.0, "t1": 12.0}])
        k = itv_kpis(ev, iv, W)
        assert k["empty_ratio"] == pytest.approx(0.5)  # 400 empty / (400 empty + 400 loaded)
        assert k["job_wait_mean_h"] == pytest.approx(3.0)
        assert k["frac_late"] == pytest.approx(0.5)
        assert k["distance_m"] == pytest.approx(1000.0)
        assert k["utilisation"] == pytest.approx(0.5)
        assert np.isnan(k["crane_wait_for_itv_h"])


class TestGateKpis:
    def test_empty(self):
        k = gate_kpis(pd.DataFrame(), pd.DataFrame(), W)
        assert np.isnan(k["wait_mean_h"]) and k["n_trucks"] == 0

    def test_wait_turnaround_queue(self):
        rows = [{"event_type": "truck_gate_in", "entity_id": "TK1", "truck_id": "TK1", "t": 1.0, "wait_h": 2.0,
                 "on_time": True},
                {"event_type": "truck_gate_in", "entity_id": "TK2", "truck_id": "TK2", "t": 2.0, "wait_h": 4.0,
                 "on_time": False},
                {"event_type": "truck_gate_out", "entity_id": "TK1", "truck_id": "TK1", "t": 5.0, "turnaround_h": 4.0},
                {"event_type": "truck_gate_out", "entity_id": "TK2", "truck_id": "TK2", "t": 6.0, "turnaround_h": 4.0}]
        ev = _ev(rows)
        k = gate_kpis(ev, pd.DataFrame(), W)
        assert k["wait_mean_h"] == pytest.approx(3.0)
        assert k["turnaround_mean_h"] == pytest.approx(4.0)
        assert k["compliance"] == pytest.approx(0.5)
        assert k["queue_peak"] == 2
        assert np.isnan(k["lane_utilization"])  # no capacity event -> NaN, never 0


class TestRailKpis:
    def test_empty(self):
        k = rail_kpis(pd.DataFrame(), pd.DataFrame(), W)
        assert np.isnan(k["dwell_mean_h"]) and k["n_trains"] == 0

    def test_dwell_productivity_and_delay(self):
        rows = [{"event_type": "train_arrival", "entity_id": "TR1", "t": 0.0},
                {"event_type": "train_departure", "entity_id": "TR1", "t": 10.0, "teu": 50.0,
                 "dwell_h": 10.0},
                {"event_type": "train_delay", "entity_id": "TR1", "t": 1.0, "delay_h": 2.5},
                {"event_type": "rail_rolled", "entity_id": "C9", "t": 5.0}]
        ev = _ev(rows)
        k = rail_kpis(ev, pd.DataFrame(), W)
        assert k["dwell_mean_h"] == pytest.approx(10.0)
        assert k["loaded_teu"] == pytest.approx(50.0)
        assert k["loading_productivity_teu_h"] == pytest.approx(5.0)
        assert k["delay_mean_h"] == pytest.approx(2.5)
        assert k["rolled"] == 1
        assert np.isnan(k["track_utilization"])  # no capacity event -> NaN