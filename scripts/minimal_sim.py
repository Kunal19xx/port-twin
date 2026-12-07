"""Step 2: the thinnest useful simulation. Vessels queue for berths and are served by quay cranes.

Run:  python scripts/minimal_sim.py --data data/raw
Everything here is deliberately plain so you can read it top to bottom.

Model (and its simplifications):
  * A vessel arrives at `actual_eta_h` (from vessels.csv).
  * It waits FIFO for any free berth (simpy.Store holding berth ids).
  * Service time = total moves / (cranes * crane_rate * noise). cranes = min(vessel max, berth installed).
  * Not modelled yet: berth depth/length fit, yard, trucks, gate, rail, weather, breakdowns, labor.
"""
import argparse
import numpy as np
import pandas as pd
import simpy

CRANE_RATE = 28.0   # moves per hour per crane (generator's QC mean)
WARMUP_H = 24.0     # ignore vessels arriving in the first day (terminal starts empty)


def vessel_process(env, v, berth_store, berth_cranes, rng, log):
    """One vessel's life: arrive -> wait for berth -> be served -> leave. `yield` = 'wait for this'."""
    yield env.timeout(v.actual_eta_h)                     # sleep until arrival
    t_arrive = env.now
    berth_id = yield berth_store.get()                    # blocks (queues) until a berth is free
    t_start = env.now
    cranes = min(v.max_cranes, berth_cranes[berth_id])
    noise = rng.lognormal(mean=0.0, sigma=0.15)           # randomness in productivity
    service_h = (v.discharge_moves + v.load_moves) / (cranes * CRANE_RATE) * noise + 0.5  # +0.5h berthing/unberthing
    yield env.timeout(service_h)                          # berth is occupied during this time
    yield berth_store.put(berth_id)                       # free the berth for the next vessel
    log.append(dict(vessel_id=v.vessel_id, berth_id=berth_id, t_arrive=t_arrive, t_start=t_start,
                    t_end=env.now, wait_h=t_start - t_arrive, service_h=service_h,
                    moves=v.discharge_moves + v.load_moves))


def run(vessels: pd.DataFrame, berths: pd.DataFrame, seed: int) -> dict:
    """Run one replication; return KPIs."""
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    berth_store = simpy.Store(env)
    for b in berths.berth_id:
        berth_store.put(b)                                 # all berths start free
    berth_cranes = dict(zip(berths.berth_id, berths.installed_cranes))
    log = []
    for v in vessels.itertuples():
        env.process(vessel_process(env, v, berth_store, berth_cranes, rng, log))
    env.run()                                              # until no events are left
    df = pd.DataFrame(log)
    df = df[df.t_arrive >= WARMUP_H]
    span = df.t_end.max() - WARMUP_H
    return dict(wait_mean_h=df.wait_h.mean(), wait_p95_h=df.wait_h.quantile(0.95),
                berth_util=df.service_h.sum() / (span * len(berths)),
                moves_per_day=df.moves.sum() / span * 24)


def add_berths(berths: pd.DataFrame, n: int) -> pd.DataFrame:
    """Scenario helper: clone the last berth n times."""
    extra = pd.concat([berths.iloc[[-1]]] * n, ignore_index=True)
    extra["berth_id"] = [f"B{len(berths)+i+1}" for i in range(n)]
    return pd.concat([berths, extra], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--base_berths", type=int, default=0, help="keep only first N berths (0 = all) to stress the system")
    a = ap.parse_args()
    vessels = pd.read_csv(f"{a.data}/vessels.csv")
    berths = pd.read_csv(f"{a.data}/berths.csv")
    if a.base_berths:
        berths = berths.iloc[:a.base_berths]

    scenarios = {"baseline": berths, "+1 berth": add_berths(berths, 1)}
    rows = []
    for name, b in scenarios.items():
        for seed in range(a.reps):                         # SAME seeds in every scenario (paired comparison)
            rows.append(dict(scenario=name, seed=seed, **run(vessels, b, seed)))
    res = pd.DataFrame(rows)
    print(res.groupby("scenario")[["wait_mean_h", "wait_p95_h", "berth_util", "moves_per_day"]].mean().round(2))

    base = res[res.scenario == "baseline"].set_index("seed").wait_mean_h
    scen = res[res.scenario == "+1 berth"].set_index("seed").wait_mean_h
    d = (scen - base)
    print(f"\nPaired diff in mean wait (+1 berth - baseline): {d.mean():.2f} h, "
          f"95% CI [{d.mean()-1.96*d.std()/len(d)**.5:.2f}, {d.mean()+1.96*d.std()/len(d)**.5:.2f}]")
