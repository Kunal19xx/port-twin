"""Weather generator and operating-threshold logic. A-17."""
from __future__ import annotations

import math
from collections.abc import Generator
from typing import Any

import numpy as np
import pandas as pd

from port_twin.config.schema import SimConfig
from port_twin.rng.streams import StreamFactory

_HOUR = 1.0


def _qty(qty: Any, rng: np.random.Generator) -> float:
    """Resolve a ``float | DistSpec`` quantity by sampling."""
    from port_twin.distributions.factory import build_distribution

    if isinstance(qty, (int, float)):
        return float(qty)
    return float(build_distribution(qty).sample(rng))


def generate_weather(cfg: SimConfig, streams: StreamFactory) -> pd.DataFrame:
    """Hourly wind_ms (AR(1) + storm pulses), rain_mm, visibility_km, tide_m for the horizon; or replay file.
    Streams 'weather.*' depend on seed only (CRN). Columns: hour, wind_ms, rain_mm, visibility_km, tide_m."""
    w = cfg.environment.weather
    n = int(math.ceil(cfg.run.horizon_h))
    if w.model == "replay":
        if not w.replay_file:
            raise ValueError("weather.model='replay' requires weather.replay_file")
        raw = pd.read_csv(w.replay_file)
        return raw.head(n).reset_index(drop=True)

    rng = streams.stream("weather.wind")
    wind = np.empty(n)
    prev = w.wind_mean_ms
    for h in range(n):
        prev = w.wind_mean_ms + w.wind_ar1 * (prev - w.wind_mean_ms) + w.wind_sd_ms * rng.standard_normal()
        wind[h] = max(0.0, prev)
    # storm pulses: Poisson in time, amp/duration drawn per storm; triangular decay envelope.
    storm_rng = streams.stream("weather.storms")
    n_storms = int(storm_rng.poisson(w.storm_rate_per_day / 24.0 * n))
    for _ in range(n_storms):
        start = int(storm_rng.integers(0, max(1, n)))
        dur = max(1.0, _qty(w.storm_duration_h, storm_rng))
        amp = max(0.0, _qty(w.storm_wind_amp_ms, storm_rng))
        end = min(n, start + int(math.ceil(dur)))
        for h in range(start, end):
            frac = (h - start) / max(1.0, dur)
            wind[h] += amp * (1.0 - abs(2.0 * frac - 1.0))  # triangular ramp up/down
    rain_rng = streams.stream("weather.rain")
    rain = rain_rng.gamma(w.rain_gamma_shape, w.rain_gamma_scale, size=n)
    # visibility: 10 km clear baseline, quadratic rain decay, floored at 0.5 km (fog is the real
    # driver but rain-heavy hours are the observable proxy in synthetic data; A-17).
    vis = np.clip(10.0 - 0.02 * rain ** 2, 0.5, 10.0)
    tide_cfg = cfg.environment.tide
    hours = np.arange(n, dtype=float)
    tide = (tide_cfg.amplitude_m * np.sin(2.0 * math.pi * (hours - tide_cfg.phase_h) / tide_cfg.period_h)
            if tide_cfg.amplitude_m > 0 else np.zeros(n))
    return pd.DataFrame({"hour": hours, "wind_ms": wind, "rain_mm": rain,
                         "visibility_km": vis, "tide_m": tide})


def weather_process(ctx) -> Generator[Any, Any, Any]:
    """Hourly: update ``ctx.weather_state``; apply/remove Constraints: QC stop at ``qc_stop_wind_ms`` (resume
    at threshold - hysteresis), RTG likewise, ITV slow in low visibility, gate slow in heavy rain, vessel
    movements blocked below ``vessel_min_visibility_km``. Emit 'weather_stop/resume'."""
    env = ctx.env
    cfg = ctx.cfg
    env_cfg = cfg.environment
    table = generate_weather(cfg, ctx.streams)
    qc_ids = sorted(res.resource_id for res in ctx.registry.all().values() if res.kind == "qc")
    rtg_ids = sorted(res.resource_id for res in ctx.registry.all().values() if res.kind == "rtg")
    itv_ids = sorted(res.resource_id for res in ctx.registry.all().values() if res.kind == "itv")
    berth_ids = sorted(res.resource_id for res in ctx.registry.all().values() if res.kind == "berth")
    stopped: dict[str, bool] = {}  # resource_id -> currently stopped by weather
    berth_blocked = False
    itv_slowed = False  # applied-state memo: constraints are only touched on transitions

    def _res(rid: str) -> Any:
        return ctx.registry.all()[rid]

    def _stop(rid: str) -> None:
        if stopped.get(rid):
            return
        stopped[rid] = True
        # order matters: the resource_capacity invariant compares down-events vs the LAST
        # resource_state capacity, so emit the stop BEFORE capacity drops to zero.
        ctx.emit("weather_stop", resource_id=rid, wind_ms=float(ctx.weather_state.get("wind_ms", 0.0)),
                 entity_type="resource", entity_id=rid)
        _res(rid).add_constraint(_weather_constraint(rid))

    def _resume(rid: str) -> None:
        if not stopped.get(rid):
            return
        stopped[rid] = False
        ctx.emit("weather_resume", resource_id=rid, wind_ms=float(ctx.weather_state.get("wind_ms", 0.0)),
                 entity_type="resource", entity_id=rid)
        _res(rid).remove_constraint(_weather_constraint(rid).source)

    def _slow(rid: str, source: str, factor: float) -> None:
        from port_twin.resources.stateful import Constraint

        res = _res(rid)
        if source in res._constraints:
            res._constraints[source] = Constraint(source, "weather", productivity_factor=factor)
        else:
            res.add_constraint(Constraint(source, "weather", productivity_factor=factor))

    def _unslow(rid: str, source: str) -> None:
        _res(rid).remove_constraint(source)

    while True:
        hour = int(ctx.now())
        if hour >= len(table):
            return
        row = table.iloc[hour]
        ctx.weather_state["wind_ms"] = float(row.wind_ms)
        ctx.weather_state["rain_mm_h"] = float(row.rain_mm)
        ctx.weather_state["visibility_km"] = float(row.visibility_km)
        wind = float(row.wind_ms)
        vis = float(row.visibility_km)
        resume_below = env_cfg.resume_hysteresis_ms
        # QC / RTG wind stops (hysteresis: stop at threshold, resume threshold - hysteresis)
        for rid in qc_ids:
            if wind >= env_cfg.qc_stop_wind_ms:
                _stop(rid)
            elif stopped.get(rid) and wind < env_cfg.qc_stop_wind_ms - resume_below:
                _resume(rid)
        for rid in rtg_ids:
            if wind >= env_cfg.rtg_stop_wind_ms:
                _stop(rid)
            elif stopped.get(rid) and wind < env_cfg.rtg_stop_wind_ms - resume_below:
                _resume(rid)
        # ITV slow in low visibility (transition-only: idempotent re-application every hour would
        # scan all ITVs x horizon hours for no state change)
        if vis < env_cfg.itv_slow_visibility_km and not itv_slowed:
            itv_slowed = True
            for rid in itv_ids:
                _slow(rid, "weather:itv_visibility", env_cfg.itv_slow_factor)
        elif vis >= env_cfg.itv_slow_visibility_km and itv_slowed:
            itv_slowed = False
            for rid in itv_ids:
                _unslow(rid, "weather:itv_visibility")
        # vessel MOVEMENTS blocked below min visibility: a flag + events, NOT a berth constraint -
        # vessels in-stay hold the berth resource for their whole stay and must not be preempted;
        # the gate lives in the vessel decision loop (vessel_process step 2).
        blocked = vis < env_cfg.vessel_min_visibility_km
        if blocked != berth_blocked:
            berth_blocked = blocked
            ctx.vessel_move_blocked = blocked
            for rid in berth_ids:
                evt = "weather_stop" if blocked else "weather_resume"
                ctx.emit(evt, resource_id=rid, wind_ms=wind,
                         entity_type="resource", entity_id=rid)
            if not blocked:
                ctx.notify_vessel_movement_resumed()
        yield env.timeout(_HOUR)


def _weather_constraint(rid: str) -> Any:
    """The (single) weather constraint tag for a stoppable resource."""
    from port_twin.resources.stateful import Constraint

    return Constraint(f"weather:{rid}", "weather", capacity_factor=0.0)