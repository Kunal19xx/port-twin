"""Resilience KPIs (gist §6 Resilience, §10.6): time-series, not steady-state."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.metrics.kpis.base import _events_in_window


def _bin_index(t0: float, t1: float, bin_h: float) -> np.ndarray:
    """Bin-start index for [t0, t1)."""
    n = max(1, int(np.ceil((t1 - t0) / bin_h)))
    return np.array([t0 + i * bin_h for i in range(n)])


def _binned_values(values: pd.DataFrame, t_col: str, weight: str | None, idx: np.ndarray,
                   bin_h: float, agg: str = "sum") -> np.ndarray:
    """Aggregate (t, weight) rows into bins; returns array over idx (NaN where no rows)."""
    out = np.full(len(idx), np.nan)
    if values.empty:
        return out
    t = values[t_col].astype(float).to_numpy()
    w = values[weight].astype(float).to_numpy() if weight else np.ones(len(values))
    pos = np.clip(((t - idx[0]) / bin_h).astype(int), 0, len(idx) - 1)
    if agg == "mean":
        sums = np.zeros(len(idx))
        counts = np.zeros(len(idx))
        np.add.at(sums, pos, w)
        np.add.at(counts, pos, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(counts > 0, sums / counts, np.nan)
    else:
        sums = np.zeros(len(idx))
        np.add.at(sums, pos, w)
        out = sums
    return out


def kpi_timeseries(events, intervals, kpi: str, bin_h: float = 6.0) -> pd.Series:
    """Binned series of a KPI (queue, backlog, throughput, wait) indexed by bin start time."""
    if events.empty:
        t0, t1 = 0.0, 0.0
    else:
        t0 = float(events.t.min())
        t1 = float(events.t.max()) or bin_h
    idx = _bin_index(t0, max(t1, t0 + bin_h), bin_h)
    if kpi == "throughput":
        qc = _events_in_window(events, Window_of(t0, t1), "qc_move")
        rail = _events_in_window(events, Window_of(t0, t1), "train_departure")
        frames = []
        if not qc.empty:
            frames.append(qc[["t"]].assign(teu=qc.teu.astype(float)))
        if not rail.empty:
            frames.append(rail[["t"]].assign(teu=rail.teu.astype(float)))
        v = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["t", "teu"])
        return pd.Series(_binned_values(v, "t", "teu", idx, bin_h), index=idx)
    if kpi == "wait":
        dep = _events_in_window(events, Window_of(t0, t1), "vessel_departure")
        return pd.Series(_binned_values(dep, "t", "wait_h", idx, bin_h, agg="mean"), index=idx)
    if kpi == "queue":
        qs = _events_in_window(events, Window_of(t0, t1), "queue_sample")
        if not qs.empty:
            return pd.Series(_binned_values(qs, "t", "length", idx, bin_h, agg="mean"), index=idx)
        # no sampler: net vessel backlog (arrivals - berthing starts) per bin
        arr = _events_in_window(events, Window_of(t0, t1), "vessel_arrival")
        ber = _events_in_window(events, Window_of(t0, t1), "berth_start")
        v = pd.concat([pd.DataFrame({"t": arr.t.astype(float), "length": 1.0}) if not arr.empty
                       else pd.DataFrame(columns=["t", "length"]),
                       pd.DataFrame({"t": ber.t.astype(float), "length": -1.0}) if not ber.empty
                       else pd.DataFrame(columns=["t", "length"])], ignore_index=True)
        return pd.Series(_binned_values(v, "t", "length", idx, bin_h), index=idx)
    if kpi == "backlog":
        yin = _events_in_window(events, Window_of(t0, t1), "yard_in")
        yout = _events_in_window(events, Window_of(t0, t1), "yard_out")
        v = pd.concat([pd.DataFrame({"t": yin.t.astype(float), "length": 1.0}) if not yin.empty
                       else pd.DataFrame(columns=["t", "length"]),
                       pd.DataFrame({"t": yout.t.astype(float), "length": -1.0}) if not yout.empty
                       else pd.DataFrame(columns=["t", "length"])], ignore_index=True)
        v = v.sort_values("t")
        v["length"] = v.length.cumsum()
        return pd.Series(_binned_values(v, "t", "length", idx, bin_h, agg="mean"), index=idx)
    raise ValueError(f"unknown resilience kpi '{kpi}'")


def Window_of(t0: float, t1: float):  # tiny helper: full-run window for a series KPI
    from port_twin.metrics.kpis.base import Window

    return Window(t0=t0, t1=t1 + 1e-9)


def recovery_time(series: pd.Series, baseline_series: pd.Series, event_end_h: float, tol: float = 0.05,
                  sustain_bins: int = 3) -> float:
    """First time after event_end where |series - baseline| <= tol*baseline for ``sustain_bins`` consecutive
    bins, minus event_end. inf if never. Baseline = paired baseline replication (same seed)."""
    common = series.index.intersection(baseline_series.index)
    if len(common) == 0:
        return float("inf")
    s = series.loc[common].astype(float)
    b = baseline_series.loc[common].astype(float)
    after = s.index[s.index > event_end_h]
    run = 0
    for t in after:
        bv = b.loc[t]
        ok = np.isfinite(bv) and np.isfinite(s.loc[t]) and abs(s.loc[t] - bv) <= tol * abs(bv)
        run = run + 1 if ok else 0
        if run >= sustain_bins:
            # first bin of the sustained run
            start = t - (run - 1) * float(s.index[1] - s.index[0]) if len(s.index) > 1 else float(t)
            return max(0.0, float(start) - event_end_h)
    return float("inf")


def resilience_summary(scn_events, base_events, event_window: tuple) -> dict:
    """peak queue, peak backlog, lost throughput (TEU), AUC of KPI deviation, recovery time, and
    ``next_bottleneck`` = subsystem with highest utilisation increase after the event (cascade).

    ``event_window`` = (t_start, t_end) of the disruption. Utilisation is proxied by bin-wise event
    rates per subsystem (quay/gate/rail/yard) because raw utilisation intervals are not passed.
    """
    t0 = float(event_window[0])
    t1 = float(event_window[1])
    w_scn = (t0, max(t1, t0 + 1e-9))
    out: dict[str, Any] = {"event_window": (t0, t1)}

    # peak queue / backlog inside the event window
    for name, kpi in (("peak_queue", "queue"), ("peak_backlog", "backlog")):
        s = kpi_timeseries(scn_events, pd.DataFrame(), kpi)
        within = s[(s.index >= t0) & (s.index < t1)]
        out[name] = float(within.max()) if len(within) else float("nan")

    # lost TEU + AUC of throughput deviation vs the paired baseline
    s_tp = kpi_timeseries(scn_events, pd.DataFrame(), "throughput")
    b_tp = kpi_timeseries(base_events, pd.DataFrame(), "throughput")
    idx = s_tp.index.intersection(b_tp.index)
    idx = idx[(idx >= t0) & (idx < t1)]
    lost = 0.0
    auc = 0.0
    if len(idx) > 1:
        dev = b_tp.loc[idx].to_numpy() - s_tp.loc[idx].to_numpy()
        dev = np.nan_to_num(dev)
        lost = float(np.clip(dev.sum(), 0.0, None))  # lost TEU = max(0, base - scn) summed
        auc = float(np.trapezoid(np.abs(dev), idx.to_numpy())) if hasattr(np, "trapezoid") \
            else float(np.trapz(np.abs(dev), idx.to_numpy()))
    out["lost_teu"] = lost
    out["auc_throughput_deviation"] = auc
    out["recovery_time_h"] = recovery_time(s_tp, b_tp, t1)

    # next bottleneck: subsystem whose activity rate rises most after the event
    subs = {"quay": "qc_move", "gate": "truck_gate_in", "rail": "train_departure", "yard": "yard_in"}
    deltas: dict[str, float] = {}
    pre = (0.0, t0)
    # compute deltas over comparable spans right after the event vs before it
    span = min(6.0, max(t1 - t0, 1.0))
    post = (t1, t1 + span)
    for name, etype in subs.items():
        def rate(df, w) -> float:
            s = max(0.0, w[1] - w[0])
            return len(_events_in_window(df, Window_of(*w), etype)) / s if s > 0 else float("nan")

        post_r, pre_r = rate(scn_events, post), rate(scn_events, pre)
        deltas[name] = float(post_r - pre_r) if np.isfinite(post_r) and np.isfinite(pre_r) \
            else float("nan")
    finite = {k: v for k, v in deltas.items() if np.isfinite(v)}
    out["utilisation_delta_by_subsystem"] = deltas
    out["next_bottleneck"] = max(finite, key=finite.get) if finite else None
    return out