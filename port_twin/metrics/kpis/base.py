"""KPI registry. Each KPI: name, unit, definition, source events, aggregation. Gist §6."""
from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class KPIDefinition:
    """Metadata also rendered into docs/KPI_DEFINITIONS.md (single source for docs and code).

    Attributes:
        name: unique key. unit: e.g. 'h', 'TEU/day', 'ratio'. group: vessel|quay|yard|transport|gate|rail|
        throughput|labor|resilience|economics|environment|health. source: event types/intervals used.
        formula: human-readable definition. higher_is_better: bool|None.
        in_unit_interval: bool (bounds check).
    """

    name: str
    unit: str
    group: str
    source: str
    formula: str
    higher_is_better: bool | None = None
    in_unit_interval: bool = False


KPI_REGISTRY: dict[str, tuple[KPIDefinition, Callable[..., Any]]] = {}


def register_kpi(defn: KPIDefinition) -> Callable[..., Any]:
    """Decorator registering ``fn(events, intervals, window) -> float|dict`` under ``defn``."""

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        if defn.name in KPI_REGISTRY:
            msg = f"KPI '{defn.name}' already registered"
            raise ValueError(msg)
        KPI_REGISTRY[defn.name] = (defn, fn)
        return fn

    return decorate


@dataclass(frozen=True)
class Window:
    """Analysis window [t0, t1); warm-up excluded in steady-state mode; full transient otherwise (gist §7)."""

    t0: float
    t1: float


def compute_all(events: pd.DataFrame, intervals: pd.DataFrame, window: Window,
                cfg: Any) -> dict[str, Any]:
    """Run every registered KPI; returns {name: value}. Never mutates inputs; NaN (not 0) when undefined."""
    out: dict[str, Any] = {}
    for name in sorted(KPI_REGISTRY):
        _defn, fn = KPI_REGISTRY[name]
        try:
            arity = len(inspect.signature(fn).parameters)
        except (TypeError, ValueError):  # builtins without introspectable signatures
            arity = 3
        value = fn(events, intervals, window, cfg) if arity >= 4 else fn(events, intervals, window)
        if isinstance(value, dict):  # grouped KPIs are flattened into the result
            out.update(value)
        else:
            out[name] = float(value) if value is not None else float("nan")
    return out


def utilization(intervals: pd.DataFrame, entity_ids: list[str],
                working_states: tuple[str, ...] = ("working",), window: Window | None = None,
                exclude_causes: tuple[str, ...] = ("maintenance",)) -> float:
    """Working time over the window, minus excluded planned-maintenance time; clipped, in [0,1]."""
    if intervals.empty:
        return float("nan")
    t0 = window.t0 if window else 0.0
    t1 = window.t1 if window else float(intervals.t1.max())
    span = t1 - t0
    if span <= 0:
        return float("nan")
    sub = intervals[intervals.entity_id.isin(entity_ids)]
    if sub.empty:
        return float("nan")
    denom = 0.0
    numer = 0.0
    for eid in entity_ids:
        rows = sub[sub.entity_id == eid]
        if rows.empty:
            continue
        excluded = 0.0
        for _, r in rows.iterrows():
            a0, a1 = max(r.t0, t0), min(r.t1, t1)
            if a1 <= a0:
                continue
            if r.cause in exclude_causes:
                excluded += a1 - a0
            elif r.state in working_states:
                numer += a1 - a0
        denom += (t1 - t0) - excluded
    if denom <= 0:
        return float("nan")
    return float(min(1.0, numer / denom))


def _events_in_window(events: pd.DataFrame, window: Window, event_type: str) -> pd.DataFrame:
    """Rows of one event type inside [t0, t1)."""
    if events.empty:
        return events
    mask = ((events.t >= window.t0) & (events.t < window.t1)
            & (events.event_type.astype(str) == event_type))
    return events[mask]


def _safe_quantile(series: pd.Series, q: float) -> float:
    """NaN for empty input, else the quantile."""
    if series.empty:
        return float("nan")
    return float(np.quantile(series, q))