# Port Twin — a configuration-driven digital twin of a container terminal

A **discrete-event simulation of a container port** (SimPy), built so that a *scenario* is nothing
more than a YAML overlay on one baseline config — no new code to ask *what if*. One engine runs
every case; **common random numbers (CRN)** pair every scenario against the baseline so the
differences you see are real, not noise. Each replication emits **50 KPIs**, an append-only event
log, and a cost breakdown.

> **Status:** core model complete, test suite green (**150 passed**). Optional Phase 9
> (CP-SAT berth optimization, Streamlit dashboard, live sync) implemented.
> All numbers below come from **synthetic** data and are labelled **NOT VALIDATED** until the model
> is calibrated to a real terminal's history.

![Scenario impact vs baseline](docs/figures/scenario_effects.png)

*Paired % change vs baseline (20 replications, CRN). Red = increase, blue = decrease. Every cell is
a paired-t / Wilcoxon-tested effect; `port-twin compare` writes the full effect sizes, confidence
intervals and p-values to `paired_differences.csv`.*

---

## What the twin tells you

Five questions, answered from the same engine, paired against one baseline:

| Scenario | Throughput | Vessel wait | Total cost | Berth util. | What it shows |
| --- | ---: | ---: | ---: | ---: | --- |
| **Baseline** (4 berths) | 605 TEU/day | 0.51 h | $1.52 M | 21.5 % | reference |
| **Add a 5th berth** | +0.6 % | **−37.0 %** | **−1.2 %** | −17.4 % | capacity buys *reliability*, not volume — waits collapse, cost falls |
| **Demand +25 %** | **+23.7 %** | **+125.9 %** | +10.1 % | +13.3 % | volume flows, but congestion compounds faster than volume |
| **Crane go-slow (−40 % speed)** | ~0 % | +2.4 % | +0.5 % | ~0 % | a *rate* shock lengthens service (+10.6 %, p<0.001) without closing the port |
| **Quay-crane strike (48 h)** | **−2.8 %** | −2.0 % | **+6.7 %** | −3.7 % | a labour shock is expensive long after the pickets leave |
| **Cyber / TOS outage (24 h)** | ~0 % | +0.8 % | +0.4 % | ~0 % | systems-down degrades the *rate* of everything the TOS drives (+12.0 % service) |

Baseline reference: 605.5 TEU/day · 0.51 h mean wait · 10.4 h turnaround · $1,518,230 total cost ·
21.5 % berth utilisation. Effects are paired-t tests over 20 replications; `p` and confidence
intervals are in `paired_differences.csv`.

![Headline outcomes](docs/figures/headline_outcomes.png)

---

## Disruption analysis: a cyber / TOS outage

A terminal operating system (TOS) outage doesn't *break* the cranes — it strips the stowage plans,
so the terminal falls back to manual operation at a reduced rate. The twin models that with a
`system:` dependency: `topology.systems` declares what a system serves, and an outage degrades
exactly those resources to the system's `fallback_factor` (30 % here) — as a **rate** reduction, not
a capacity cut, so single-server equipment (every QC/ITV) keeps working instead of flooring to zero.

![Cyber outage timeline](docs/figures/cyber_outage_timeline.png)

At t = 100 h the outage degrades **37 served resources** (ITVs, quay cranes, gate) to the 30 %
fallback rate; an 8 h recovery ramp returns them by ~t = 132 h. Port throughput is unchanged — the
terminal is lightly loaded, so it *absorbs* the slowdown — but vessel service time rises 12 % and
total cost 0.4 % (both p<0.005). That is the signature of a resilience plan worth having: the port
does not stop, it just runs slower and costs more until the system is back.

---

## Sensitivity: where does throughput actually come from?

One-at-a-time ±10 % sensitivity (CRN-paired) on `throughput_teu_per_day`:

![Sensitivity tornado](docs/figures/sensitivity_tornado.png)

At the baseline 21.5 % berth load the terminal is **demand-limited, not capacity-limited**: throughput
responds to demand parameters (volume, vessel arrival rate) and is essentially *insensitive* to crane,
ITV and gate speed — there is slack capacity everywhere. That is a decision-relevant finding: buying
more cranes would not move throughput at current demand, while a demand shift would. (Re-run the
sensitivity at higher load and the capacity bars grow — the twin localises the binding constraint.)

---

## How it works

- **Discrete-event core (SimPy).** Vessel arrivals → berth allocation → quay-crane service → yard
  (RTGs) → horizontal transport (ITVs) → gate (trucks) / rail, with labour shifts, equipment
  reliability (MTBF/MTTR), weather, and a cost model. KPIs are computed from the **event log only** —
  processes never compute metrics, they `emit` events.
- **Config-driven scenarios.** A scenario is a dict of dotted-path overrides on `configs/baseline.yaml`
  (`extends` + `overrides`), validated against a strict schema (`extra="forbid"`). Compound scenarios
  compose several overlays.
- **Determinism & CRN.** Every random draw comes from a named stream seeded by `(seed, replication)`;
  scenario never enters stream names, so baseline and scenario see identical demand realisations.
  Regression tests pin a golden KPI snapshot to 1e-6.
- **Resources as stateful objects.** Berths, cranes, ITVs, gate lanes, reach stackers are
  `StatefulResource`s with a capacity/productivity constraint algebra (A-18); disruptions, breakdowns
  and weather compose into them via `min`/`product`.
- **Verification built in.** M/M/c queueing checks, degenerate hand-calculable cases, and invariants
  run on every replication.

### Terminal modelled (baseline)

| Element | Scale |
| --- | --- |
| Berths | 4 × 400 m, 3 quay cranes each (12 QC) |
| Yard | 12 blocks, 34 bays × 6 rows × 5 tiers, 2 RTGs each (24 RTG) |
| Gate | 6 inbound + 6 outbound lanes |
| Rail | 2 tracks, 4 reach stackers |
| Horizontal transport | 24 internal trucks (ITVs) |
| Vessel mix | 50 % feeder / 35 % panamax / 15 % neopanamax |
| Horizon | 336 h (14 days), 24 h warm-up, weekly demand profile |

---

## Quick start

```bash
pip install -e ".[dev]"          # or: pip install -e ".[sensitivity,dashboard,optimization]"

# baseline, 20 replications on 8 cores
python -m port_twin.cli run --config configs/baseline.yaml --reps 20 --jobs 8 --out runs/baseline

# a scenario overlay, then a paired comparison against the baseline
python -m port_twin.cli run     --config configs/baseline.yaml \
    --scenario configs/scenarios/cyber_outage.yaml --reps 20 --jobs 8 --out runs/demo
python -m port_twin.cli compare --config configs/baseline.yaml \
    --scenario configs/scenarios/cyber_outage.yaml --reps 20 --out runs/demo
```

`compare` writes `paired_differences.csv` (effect sizes + CIs + p-values), `bottlenecks.csv`
(binding-constraint shift) and `economic_impact.csv` (NPV / payback of capex scenarios). Replications
are **resumable** — `runs/` is a cache keyed on config hash, so re-runs are instant.

Regenerate the figures above from any run directory:

```bash
python scripts/make_figures.py --runs runs/demo --out docs/figures
```

### Scenario catalog (`configs/scenarios/`)

| File | Question |
| --- | --- |
| `add_one_berth.yaml` | what-if a 5th berth |
| `demand_growth_25.yaml` | +25 % volume |
| `qc_go_slow.yaml` | reduced crane productivity |
| `quay_crane_strike.yaml` | quay-crane labour disruption |
| `cyber_outage.yaml` | TOS / systems down |
| `cyclone_closure.yaml` | berths closed during a cyclone, then recovery |
| `compound_cyclone_strike_surge.yaml` | several disruptions compounding |
| `sweep_cranes_demand.yaml` | parameter-sweep input |

---

## Repository layout

```
port_twin/     config · rng · distributions · entities · resources · sim ·
               metrics/kpis · disruptions · verification · experiments · cli
configs/       baseline.yaml + scenario overlays + event_templates.yaml
scripts/       generate_data.py · make_figures.py
tests/         unit · invariants · regression (CRN/golden) · statistical · verification
docs/          MODEL_SPEC · KPI_DEFINITIONS · ASSUMPTIONS · V&V · SCENARIO_CATALOG · figures/
runs/          simulation output (gitignored, resumable)
```

Key documents: [`docs/MODEL_SPEC.md`](docs/MODEL_SPEC.md) (mathematical spec) ·
[`docs/KPI_DEFINITIONS.md`](docs/KPI_DEFINITIONS.md) (every KPI, formula, window) ·
[`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md) (numbered A-xx, cited in code) ·
[`docs/VERIFICATION_VALIDATION.md`](docs/VERIFICATION_VALIDATION.md) (V&V plan).

## Tests

```bash
pytest                      # full suite (fast when the runs/ cache is warm)
pytest -m "not slow"        # quick dev loop
```

## Caveats

- **NOT VALIDATED.** Parameters are synthetic / literature-derived placeholders
  (`configs/baseline.yaml` marks dev-speed-up values with `[SYN]`). Calibrate against real history
  (`port-twin calibrate`) before drawing operational conclusions.
- The yard / gate / rail / ITV *processes* are simulated and logged, but their dedicated scalar KPI
  helpers are not yet wired into the registry — the emitted KPI set focuses on vessel, berth, quay,
  throughput, cost and labour.
- Optional extras (SALib, Streamlit, OR-Tools) are probed at import; a missing extra degrades to a
  clear error, never a silent fallback.

## License

Add a license file before publishing (e.g. MIT).