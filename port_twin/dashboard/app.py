"""Streamlit dashboard (Phase 9). Reads stored run artefacts only; never runs the engine in the UI thread."""
from __future__ import annotations

import glob
import json
import os
from typing import Any

# Artefact layout written by experiments.runner.run_once:
#   <runs_dir>/<scenario>/rep_<k>/{events.parquet, intervals.parquet, kpis.json, manifest.json}
_SUPPORTED_PAGES = ("comparison", "timeseries", "gantt", "config_diff", "assumptions", "validation")


def discover_runs(runs_dir: str = "runs") -> dict[str, list[str]]:
    """Map scenario name -> sorted replication dirs that contain a kpis.json (a finished run)."""
    out: dict[str, list[str]] = {}
    for kpath in sorted(glob.glob(os.path.join(runs_dir, "*", "*", "kpis.json"))):
        parts = kpath.split(os.sep)
        scenario, rep = parts[-3], parts[-2]
        if scenario.startswith("_"):  # scratch dirs (runs/_test_*) are not dashboard content
            continue
        out.setdefault(scenario, []).append(os.path.dirname(kpath))
    return {s: sorted(rs) for s, rs in out.items()}


def load_kpis(rep_dir: str) -> dict[str, Any]:
    """One replication's kpis.json (KPIs + costs, already JSON-safe)."""
    with open(os.path.join(rep_dir, "kpis.json")) as fh:
        return json.load(fh)


def load_events(rep_dir: str):
    """One replication's events.parquet as a DataFrame (empty DataFrame when absent)."""
    import pandas as pd

    path = os.path.join(rep_dir, "events.parquet")
    if not os.path.isfile(path):
        return pd.DataFrame()
    return pd.read_parquet(path)


def main() -> None:
    """Pages: scenario comparison (paired diffs + CIs), KPI time series with event overlays, Gantt, config diff,
    assumptions panel, validation status."""
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - optional extra
        msg = "dashboard requires the 'dashboard' extra: pip install -e \".[dashboard]\""
        raise SystemExit(msg) from exc

    st.set_page_config(page_title="Port Twin", layout="wide")
    st.sidebar.header("Runs")
    runs = discover_runs()
    if not runs:
        st.warning("No finished runs found under runs/ — run `port-twin run` first.")
        return
    scenarios = st.sidebar.multiselect("Scenarios", sorted(runs), default=sorted(runs)[:1])
    page = st.sidebar.radio("Page", list(_SUPPORTED_PAGES))

    if page == "comparison":
        _page_comparison(st, scenarios)
    elif page == "timeseries":
        _page_timeseries(st, scenarios)
    elif page == "gantt":
        _page_gantt(st, scenarios)
    elif page == "config_diff":
        _page_config_diff(st, scenarios)
    elif page == "assumptions":
        _page_assumptions(st)
    else:
        _page_validation(st)


def _kpis_frame(runs: dict[str, list[str]], scenarios: list[str]):
    import pandas as pd

    rows = []
    for s in scenarios:
        for rep in runs[s]:
            rows.append({"scenario": s, "rep": int(rep.rsplit("_", 1)[-1]), **load_kpis(rep)})
    return pd.DataFrame(rows)


def _page_comparison(st, scenarios: list[str]) -> None:
    """Paired differences + 95 % CIs between the first two selected scenarios."""
    import numpy as np

    runs = discover_runs()
    df = _kpis_frame(runs, scenarios)
    numeric = df.select_dtypes("number")
    summary = numeric.groupby(df["scenario"]).agg(["mean", "std", "count"])
    st.subheader("KPI comparison (mean ± 95 % CI over replications)")
    st.dataframe(summary)
    if len(scenarios) >= 2:
        a, b = scenarios[0], scenarios[1]
        paired = []
        for kpi in numeric.columns.drop("rep"):
            va = df.loc[df.scenario == a, kpi].to_numpy(dtype=float)
            vb = df.loc[df.scenario == b, kpi].to_numpy(dtype=float)
            n = min(len(va), len(vb))
            if n < 2:
                continue
            d = vb[:n] - va[:n]
            se = float(np.std(d, ddof=1) / np.sqrt(n))
            paired.append({"kpi": kpi, "diff": float(np.mean(d)), "ci95": 1.96 * se})
        st.subheader(f"Paired diffs ({b} − {a}) with 95 % CI")
        st.dataframe(paired)


def _page_timeseries(st, scenarios: list[str]) -> None:
    """Event-derived time series (cumulative counts) per selected scenario."""
    runs = discover_runs()
    for s in scenarios:
        st.subheader(s)
        ev = load_events(runs[s][0])
        if ev.empty:
            st.info("no events")
            continue
        counts = ev.groupby(["t", "event_type"]).size().unstack(fill_value=0).cumsum()
        st.line_chart(counts)


def _page_gantt(st, scenarios: list[str]) -> None:
    """Berth occupancy Gantt (service_start → vessel_departure stays from the event log)."""
    runs = discover_runs()
    for s in scenarios:
        st.subheader(f"{s} — berth occupancy")
        ev = load_events(runs[s][0])
        if ev.empty or "berth_id" not in ev.columns:
            st.info("no berth events")
            continue
        starts = ev[ev.event_type == "service_start"][["t", "entity_id", "berth_id"]]
        ends = ev[ev.event_type == "vessel_departure"][["t", "entity_id"]]
        joined = starts.merge(ends, on="entity_id", how="left", suffixes=("_start", "_end"))
        st.dataframe(joined.rename(columns={"t_start": "start_h", "t_end": "end_h",
                                            "entity_id": "vessel", "berth_id": "berth"}))


def _page_config_diff(st, scenarios: list[str]) -> None:
    """manifest.json diff of the first replication of each selected scenario."""
    import yaml

    runs = discover_runs()
    manifests = {s: json.load(open(os.path.join(runs[s][0], "manifest.json"))) for s in scenarios}
    st.code(yaml.safe_dump(manifests, sort_keys=False), language="yaml")


def _page_assumptions(st) -> None:
    """Static assumptions panel (docs/ASSUMPTIONS.md A-xx IDs)."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                        "docs", "ASSUMPTIONS.md")
    if os.path.isfile(path):
        with open(path) as fh:
            st.markdown(fh.read())
    else:
        st.info("docs/ASSUMPTIONS.md not found")


def _page_validation(st) -> None:
    """Latest validation_report.json (written by `port-twin validate`)."""
    for path in sorted(glob.glob("runs/**/validation_report.json", recursive=True)):
        with open(path) as fh:
            st.subheader(path)
            st.json(json.load(fh))
        return
    st.info("no validation_report.json found — run `port-twin validate` first")


if __name__ == "__main__":
    main()