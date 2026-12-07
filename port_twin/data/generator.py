"""Synthetic raw-data generator (WORKING implementation).

Produces an internally consistent dataset:
  berths, yard_blocks, yard_berth_distance, equipment, vessels, containers,
  trains, gate_appointments, labor_shifts, weather_hourly  (+ parameters dict).

Consistency guarantees (checked by `check_internal_consistency`):
  * every container references an existing vessel
  * #import containers per vessel == vessel.discharge_moves
  * #export containers per vessel == vessel.load_moves
  * every rail container references an existing train; truck containers have a gate appointment
  * export containers are available in the yard before their vessel's scheduled ETD
All times are hours since t=0.  Same seed => identical output.
"""
from __future__ import annotations
import json, os
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from port_twin.config import GeneratorConfig

VESSEL_CLASSES = {  # loa_m, draft_m, (min_moves, max_moves), share, max_cranes
    "feeder": (180.0, 9.5, (150, 600), 0.50, 2),
    "panamax": (300.0, 13.0, (600, 1800), 0.35, 3),
    "neopanamax": (366.0, 15.0, (1500, 3500), 0.15, 4),
}
CONTAINER_TYPES = ["dry", "reefer", "dangerous", "empty"]
CONTAINER_TYPE_P = [0.84, 0.08, 0.03, 0.05]
RAIL_CYCLE_H = 12.0


def _berths(cfg: GeneratorConfig, rng) -> pd.DataFrame:
    rows = []
    for i in range(cfg.n_berths):
        rows.append(dict(berth_id=f"B{i+1}", length_m=400.0,
                         depth_m=16.0 if i < cfg.n_berths - 1 else 14.5,
                         x_position_m=i * 420.0, max_cranes=4,
                         installed_cranes=cfg.qc_per_berth))
    return pd.DataFrame(rows)


def _yard(cfg: GeneratorConfig, rng, berths: pd.DataFrame):
    rows, dist = [], []
    for j in range(cfg.n_yard_blocks):
        bays, nrows, tiers = int(rng.integers(30, 41)), 6, 5
        x = (j % max(1, cfg.n_yard_blocks // 3)) * 140.0
        rows.append(dict(block_id=f"Y{j+1}", bays=bays, rows=nrows, tiers=tiers,
                         capacity_teu=bays * nrows * tiers,
                         reefer_slots=int(bays * nrows * 0.12) if j % 4 == 0 else 0,
                         dg_allowed=bool(j % 6 == 5), x_position_m=x,
                         dist_gate_m=300.0 + 120.0 * (j // 4),
                         dist_rail_m=250.0 + 150.0 * ((j + 2) // 4)))
        for _, b in berths.iterrows():
            dist.append(dict(block_id=f"Y{j+1}", berth_id=b.berth_id,
                             distance_m=round(150.0 + abs(x - b.x_position_m) * 0.8
                                              + 100.0 * (j // 4) + rng.uniform(0, 40), 1)))
    return pd.DataFrame(rows), pd.DataFrame(dist)


def _equipment(cfg: GeneratorConfig, rng, berths, blocks) -> pd.DataFrame:
    rows = []
    def add(eid, typ, home, rate, mtbf, mttr, cost):
        rows.append(dict(equipment_id=eid, type=typ, home=home, rate_per_h=round(rate, 2),
                         mtbf_h=round(mtbf, 1), mttr_h=round(mttr, 2), hourly_cost=cost))
    n = 0
    for _, b in berths.iterrows():
        for _ in range(int(b.installed_cranes)):
            n += 1
            add(f"QC{n}", "QC", b.berth_id, rng.normal(28, 3), rng.normal(300, 40), rng.normal(6, 1), 220.0)
    for j, blk in blocks.iterrows():
        for k in range(2):
            add(f"RTG{j+1}_{k+1}", "RTG", blk.block_id, rng.normal(20, 2), rng.normal(250, 30), rng.normal(5, 1), 95.0)
    for i in range(cfg.n_itv):
        add(f"ITV{i+1}", "ITV", "pool", rng.normal(25, 2) * 1000 / 60, rng.normal(180, 25), rng.normal(3, 0.5), 40.0)  # rate = m/min
    for i in range(cfg.n_rs):
        add(f"RS{i+1}", "RS", "rail", rng.normal(14, 2), rng.normal(200, 30), rng.normal(4, 1), 70.0)
    return pd.DataFrame(rows)


def _vessels(cfg: GeneratorConfig, rng) -> pd.DataFrame:
    horizon_h = cfg.horizon_days * 24.0
    names, probs = list(VESSEL_CLASSES), [v[3] for v in VESSEL_CLASSES.values()]
    t, rows, i = rng.exponential(24.0 / cfg.vessels_per_day), [], 0
    while t < horizon_h:
        i += 1
        cls = str(rng.choice(names, p=probs))
        loa, draft, (lo, hi), _, maxc = VESSEL_CLASSES[cls]
        moves = int(rng.uniform(lo, hi) * cfg.container_scale)
        dis = max(5, int(moves * rng.uniform(0.45, 0.6)))
        load = max(5, int(dis * rng.uniform(0.8, 1.1)))
        est_service = (dis + load) / (maxc * 0.8 * 28.0)
        delay = float(rng.gamma(1.5, 3.0) - 2.0)
        eta = t + delay
        rows.append(dict(vessel_id=f"V{i:04d}", name=f"MV {cls.title()} {i}", vessel_class=cls,
                         loa_m=round(loa + rng.normal(0, 5), 1), draft_m=round(draft + rng.normal(0, 0.4), 2),
                         scheduled_eta_h=round(t, 2), actual_eta_h=round(max(0.0, eta), 2),
                         discharge_moves=dis, load_moves=load, priority=int(rng.choice([1, 2, 3], p=[.2, .5, .3])),
                         max_cranes=maxc, est_service_h=round(est_service, 2),
                         scheduled_etd_h=round(t + est_service + rng.uniform(4, 12), 2)))
        t += rng.exponential(24.0 / cfg.vessels_per_day)
    return pd.DataFrame(rows)


def _containers(cfg: GeneratorConfig, rng, vessels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def base(cid, vid):
        typ = str(rng.choice(CONTAINER_TYPES, p=CONTAINER_TYPE_P))
        size = int(rng.choice([20, 40], p=[0.4, 0.6]))
        w = 0.0 if typ == "empty" else float(np.clip(rng.normal(14 if size == 20 else 20, 5), 3, 30))
        return dict(container_id=cid, vessel_id=vid, size_ft=size, teu=1 if size == 20 else 2,
                    cargo_type=typ, weight_t=round(w, 1))
    for _, v in vessels.iterrows():
        for k in range(int(v.discharge_moves)):
            r = base(f"{v.vessel_id}-I{k:05d}", v.vessel_id)
            mode = "truck" if r["cargo_type"] == "empty" else str(rng.choice(["truck", "rail"], p=[.75, .25]))
            dwell = float(np.clip(rng.exponential(60.0), 6.0, 240.0))
            hold = bool(rng.random() < 0.05)
            r.update(flow="import", inland_mode=mode,
                     ready_h=round(v.actual_eta_h + v.est_service_h + dwell, 2),  # planned pickup (truck) / later snapped to train
                     customs_hold=hold, hold_release_h=round(v.actual_eta_h + v.est_service_h + dwell + (rng.uniform(6, 48) if hold else 0), 2))
            rows.append(r)
        for k in range(int(v.load_moves)):
            r = base(f"{v.vessel_id}-E{k:05d}", v.vessel_id)
            mode = "truck" if r["cargo_type"] == "empty" else str(rng.choice(["truck", "rail"], p=[.75, .25]))
            gate_in = max(0.0, v.scheduled_etd_h - float(rng.uniform(8, 96)))  # 0 => initial yard inventory
            r.update(flow="export", inland_mode=mode, ready_h=round(gate_in, 2),
                     customs_hold=False, hold_release_h=round(gate_in, 2))
            rows.append(r)
    return pd.DataFrame(rows)


def _trains_and_gate(cfg: GeneratorConfig, rng, containers: pd.DataFrame):
    horizon_h = cfg.horizon_days * 24.0
    last = containers.ready_h.max() if len(containers) else horizon_h
    n_tr = int((max(horizon_h, last) + 48) // RAIL_CYCLE_H) + 1
    arr = np.arange(n_tr) * RAIL_CYCLE_H + 3.0
    containers["train_id"] = ""
    rail = containers.inland_mode == "rail"
    imp = rail & (containers.flow == "import")
    exp_ = rail & (containers.flow == "export")
    idx_i = np.searchsorted(arr, containers.loc[imp, "ready_h"].values, side="left").clip(0, n_tr - 1)
    idx_e = (np.searchsorted(arr, containers.loc[exp_, "ready_h"].values, side="right") - 1).clip(0, n_tr - 1)
    containers.loc[imp, "train_id"] = [f"T{k+1:04d}" for k in idx_i]
    containers.loc[exp_, "train_id"] = [f"T{k+1:04d}" for k in idx_e]
    containers.loc[imp, "ready_h"] = arr[idx_i]
    containers.loc[exp_, "ready_h"] = arr[idx_e]
    containers.loc[imp, "hold_release_h"] = np.maximum(containers.loc[imp, "hold_release_h"], containers.loc[imp, "ready_h"])
    cnt = containers[rail].groupby("train_id").teu.sum()
    trains = pd.DataFrame(dict(train_id=[f"T{k+1:04d}" for k in range(n_tr)], arrival_h=arr,
                               departure_h=arr + 4.0, track=[k % cfg.rail_tracks + 1 for k in range(n_tr)]))
    trains["slot_capacity_teu"] = [max(40, int(np.ceil(cnt.get(t, 0) * 1.15))) for t in trains.train_id]
    trk = containers[containers.inland_mode == "truck"]
    appts = pd.DataFrame(dict(
        truck_id=[f"TK{k+1:06d}" for k in range(len(trk))], container_id=trk.container_id.values,
        direction=np.where(trk.flow.values == "export", "IN", "OUT"),
        appointment_h=trk.ready_h.values,
        actual_arrival_h=np.maximum(0.0, trk.ready_h.values + rng.normal(0, 0.5, len(trk))).round(3)))
    return containers, trains, appts


def _labor(cfg: GeneratorConfig, rng) -> pd.DataFrame:
    base = {"qc_operator": cfg.n_berths * cfg.qc_per_berth, "rtg_operator": cfg.n_yard_blocks * 2,
            "itv_driver": cfg.n_itv, "rs_operator": cfg.n_rs, "gate_clerk": cfg.gate_lanes_in + cfg.gate_lanes_out}
    rows = []
    for d in range(cfg.horizon_days + 3):
        for s in range(3):
            for role, n in base.items():
                absent = rng.binomial(n, 0.04)
                rows.append(dict(day=d, shift=s, start_h=d * 24 + s * 8, end_h=d * 24 + (s + 1) * 8,
                                 role=role, planned_headcount=n, available_headcount=n - absent))
    return pd.DataFrame(rows)


def _weather(cfg: GeneratorConfig, rng) -> pd.DataFrame:
    H = (cfg.horizon_days + 3) * 24
    wind, w = np.zeros(H), 6.0
    for h in range(H):
        w = 0.95 * w + 0.05 * 6.0 + rng.normal(0, 0.8)
        wind[h] = max(0.0, w)
    rain = np.zeros(H)
    for _ in range(rng.poisson(0.15 * H / 24)):
        s, dur, amp = int(rng.integers(0, H)), int(rng.integers(3, 13)), rng.uniform(10, 18)
        e = min(H, s + dur)
        shape = np.sin(np.linspace(0, np.pi, e - s))
        wind[s:e] += amp * shape
        rain[s:e] += rng.gamma(2.0, 2.0, e - s) * shape
    vis = np.clip(10 - 0.8 * rain + rng.normal(0, 0.3, H), 0.2, 10)
    return pd.DataFrame(dict(hour=np.arange(H), wind_ms=wind.round(2), rain_mm=rain.round(2), visibility_km=vis.round(2)))


def generate_all(cfg: GeneratorConfig) -> Tuple[Dict[str, pd.DataFrame], dict]:
    """Generate the full dataset.

    Returns:
        (tables, parameters) where tables maps name -> DataFrame and parameters
        is a JSON-serialisable dict of operational parameters (thresholds, gate
        service times, cost defaults, seed, counts).
    """
    rng = np.random.default_rng(cfg.seed)
    berths = _berths(cfg, rng)
    blocks, dist = _yard(cfg, rng, berths)
    equip = _equipment(cfg, rng, berths, blocks)
    vessels = _vessels(cfg, rng)
    containers = _containers(cfg, rng, vessels)
    containers, trains, appts = _trains_and_gate(cfg, rng, containers)
    tables = dict(berths=berths, yard_blocks=blocks, yard_berth_distance=dist, equipment=equip,
                  vessels=vessels, containers=containers, trains=trains, gate_appointments=appts,
                  labor_shifts=_labor(cfg, rng), weather_hourly=_weather(cfg, rng))
    params = dict(seed=cfg.seed, horizon_days=cfg.horizon_days,
                  qc_stop_wind_ms=20.0, rtg_stop_wind_ms=22.0, itv_slow_visibility_km=1.0,
                  gate_lanes_in=cfg.gate_lanes_in, gate_lanes_out=cfg.gate_lanes_out,
                  gate_service_min_mean=3.0, gate_service_min_sd=1.0,
                  yard_target_utilization=0.75, maintenance_interval_h=720.0, maintenance_duration_h=8.0,
                  rail_load_rate_per_h=24.0, counts={k: int(len(v)) for k, v in tables.items()})
    return tables, params


def check_internal_consistency(tables: Dict[str, pd.DataFrame]) -> list:
    """Return a list of human-readable consistency violations (empty list == OK)."""
    errs, v, c = [], tables["vessels"], tables["containers"]
    if not set(c.vessel_id) <= set(v.vessel_id):
        errs.append("container references unknown vessel")
    for flow, col in (("import", "discharge_moves"), ("export", "load_moves")):
        cnt = c[c.flow == flow].groupby("vessel_id").size()
        for _, r in v.iterrows():
            if cnt.get(r.vessel_id, 0) != r[col]:
                errs.append(f"{r.vessel_id}: {flow} count mismatch")
    rail = c[c.inland_mode == "rail"]
    if not set(rail.train_id) <= set(tables["trains"].train_id):
        errs.append("rail container references unknown train")
    if (rail.train_id == "").any():
        errs.append("rail container without train")
    trk = c[c.inland_mode == "truck"]
    if set(trk.container_id) != set(tables["gate_appointments"].container_id):
        errs.append("truck containers and gate appointments differ")
    ex = c.merge(v[["vessel_id", "scheduled_etd_h"]], on="vessel_id")
    ex = ex[ex.flow == "export"]
    if (ex.ready_h > ex.scheduled_etd_h + 1e-6).any():
        errs.append("export container ready after vessel ETD")
    if c.container_id.duplicated().any():
        errs.append("duplicate container ids")
    return errs


def write_dataset(tables: Dict[str, pd.DataFrame], params: dict, out_dir: str) -> None:
    """Write each table to `<out_dir>/<name>.csv` and parameters to `parameters.json`."""
    os.makedirs(out_dir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    with open(os.path.join(out_dir, "parameters.json"), "w") as f:
        json.dump(params, f, indent=2)
