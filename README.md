# Port Twin — Container Port Digital Twin (SimPy)

A **configuration-driven discrete-event simulation of a container terminal**, built on SimPy.
One simulation engine; a "scenario" is nothing more than a YAML overlay on a baseline config —
no new code required to ask *what if*.

> **Status:** Phases 1–6 complete (config, RNG streams, entities, resources, simulation engine,
> KPIs, yard/transport/gate/rail processes, disruptions & weather, cost model). Test suite green.
> Outputs produced with synthetic data are labelled **NOT VALIDATED** until calibrated to real history.

---

## What is it for?

Answer operational and investment questions about a container terminal without touching the real port:

- **Disruption resilience** — cyclone closure, quay-crane strike, cyber outage: recovery time, TEU lost, peak backlog.
- **Infrastructure decisions** — add a berth, crane, gate lane, yard block, rail capacity: throughput / utilisation / cost impact.
- **Demand shifts** — ±25% volume, class-mix changes, surges.
- **Policy comparison** — FCFS vs alternatives, crane assignment, maintenance, gate appointments, using
  **common random numbers** so differences are real, not noise.
- **Verification** — M/M/c queueing checks, degenerate hand-calculable cases, invariants on every run.

## Requirements

- Python ≥ 3.10 (developed on 3.12/3.14)
- Optional extras: `sensitivity` (SALib), `dashboard` (streamlit), `optimization` (ortools)

## Install

```bash
git clone <repo-url> && cd port_twin_project
pip install -e ".[dev]"
```

## Quick start

```bash
# 1. Generate a synthetic dataset (dev stand-in for real history)
make data            # = python scripts/generate_data.py --out data/raw --seed 42
```

> **Note:** the `port-twin` CLI argument parser exists, but `cli.main` is not yet implemented
> (tracked as a future phase). Run simulations through the Python API for now:

```python
import yaml
from port_twin.config.schema import SimConfig
from port_twin.config.overlay import apply_overrides
from port_twin.experiments.replications import run_replications

# baseline: 10 replications
cfg = SimConfig.model_validate(yaml.safe_load(open("configs/baseline.yaml")))
df = run_replications(cfg, 10, "runs/baseline", "baseline")

# scenario overlay on top of the baseline (compound = apply several overrides)
over = yaml.safe_load(open("configs/scenarios/cyclone_closure.yaml"))["overrides"]
scn = SimConfig.model_validate(apply_overrides(cfg.model_dump(), over))
df = run_replications(scn, 10, "runs/cyclone", "cyclone_closure")
```

### Available scenario catalogs (`configs/scenarios/`)

| File | What it asks |
| --- | --- |
| `add_one_berth.yaml` | what-if a 5th berth |
| `cyclone_closure.yaml` | berths closed during a cyclone, then recovery |
| `quay_crane_strike.yaml` | crane labour disruption |
| `cyber_outage.yaml` | systems down |
| `demand_growth_25.yaml` | +25% volume |
| `qc_go_slow.yaml` | reduced crane productivity |
| `compound_cyclone_strike_surge.yaml` | several disruptions compounding |
| `sweep_cranes_demand.yaml` | parameter sweep input |

## Scenarios without YAML edits

Scenarios are pure config overlays (`configs/scenarios/*.yaml` applied on `configs/baseline.yaml`)
via `apply_overrides()`. Create your own by writing a small YAML with an `overrides` section.

## Outputs

Each replication writes under `<out>/<scenario>/rep_<k>/`:

- `events.parquet` — append-only event log
- `intervals.parquet` — resource state intervals
- `kpis.json` — KPIs + costs
- `manifest.json` — config hash + run metadata (used by the **resume cache**: rerunning the same
  config skips completed replications — keep `runs/` between runs for speed)

## Tests

```bash
pytest                            # full suite (~15-20 min cold; fast when runs/ cache is warm)
pytest -m "not slow"              # quick dev loop, skips long statistical tests
pytest tests/unit tests/invariants -q
```

Notes:
- The M/M/c verification tests run 30 replications × 3 parameter sets — genuinely slow from a
  cold cache; they are not hanging.
- `make lint` / `make type` wrap ruff / mypy (need a dev venv with those installed).

## Project layout

```
port_twin/        # package: config, rng, distributions, entities, resources, sim,
                      #          metrics/kpis, disruptions, verification, experiments, cli
configs/              # baseline.yaml + scenario overlays
scripts/              # generate_data.py, minimal_sim.py
tests/                # unit / invariants / regression / statistical / verification
docs/                 # MODEL_SPEC, KPI_DEFINITIONS, ASSUMPTIONS, V&V plan, ADRs
runs/                 # simulation outputs (gitignored, resumable)
```

## Key documents

- `docs/MODEL_SPEC.md` — mathematical specification
- `docs/KPI_DEFINITIONS.md` — every KPI, formula, window
- `docs/ASSUMPTIONS.md` — numbered assumptions (A-xx) cited in code
- `docs/VERIFICATION_VALIDATION.md` — V&V plan and tolerances
- `HANDOVER.md` — current state, architecture facts, build order

## License

Add a license file before publishing (e.g. MIT): contact the repo owner.