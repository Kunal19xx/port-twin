"""Stochastic disruptions: weather, breakdowns, planned maintenance."""


def weather_process(ctx):
    """Step hourly through data.weather: update ctx.weather_state; when wind >=
    params.qc_stop_wind_ms set QCs 'weather_stop' (interrupt running moves via
    process.interrupt), likewise RTGs at rtg_stop_wind_ms; resume when below
    threshold - 2 m/s (hysteresis). Record 'weather_stop'/'weather_resume'."""
    raise NotImplementedError


def breakdown_process(ctx, equipment):
    """Per equipment loop: sample time-to-failure ~ Exponential(mtbf_h) from a child rng
    (ctx.spawn_rng(equipment_id)); set state 'broken', interrupt current work, sample repair
    ~ Lognormal with mean mttr_h, restore. Record 'breakdown_start'/'breakdown_end'."""
    raise NotImplementedError


def maintenance_process(ctx, equipment):
    """Planned maintenance every params.maintenance_interval_h for maintenance_duration_h;
    only start when the equipment is idle (wait up to 12h, then force). Record events."""
    raise NotImplementedError
