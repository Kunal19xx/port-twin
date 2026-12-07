"""KPI computation from the event log."""


def compute_kpis(events, intervals, warmup_h: float, horizon_h: float) -> dict:
    """Return dict with: vessel_wait_mean_h, vessel_wait_p95_h, vessel_turnaround_mean_h,
    berth_utilization (per berth + mean), qc_utilization, rtg_utilization, itv_utilization,
    throughput_teu_per_day, gate_wait_mean_min, truck_turnaround_mean_min, yard_occupancy_peak,
    rolled_containers, rail_delay_mean_h, downtime_h by cause. Ignore events with t < warmup_h.
    Utilisations in [0,1] = working time / (horizon - warmup - scheduled-maintenance time)."""
    raise NotImplementedError


def utilization(intervals, entity_ids, working_states=("working",), t0=0.0, t1=1.0) -> float:
    """Mean utilisation of entities over [t0, t1] from state intervals, clipped to window."""
    raise NotImplementedError
