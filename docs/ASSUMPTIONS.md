# Assumption register

Columns: ID | Assumption | Used in | Why acceptable | Risk if wrong | How tested / relaxed.
"Calibrate" = value must be fitted to real data before decisions (gist §10.1).

| ID | Assumption | Used in | Rationale | Risk if wrong | Test / relax |
| --- | --- | --- | --- | --- | --- |
| A-01 | Time unit hours; t=0 is Monday 00:00 (+`start_weekday`) | all | Weekly/daily profiles need an anchor | Misaligned weekly peaks | `run.start_weekday`; profile unit test |
| A-02 | Vessel arrivals = renewal/NHPP with exponential gaps (stochastic mode) or scheduled+delay (replay) | `demand.vessels`, `distributions.arrivals` | Standard first model; schedule reliability captured by delay dist | Real arrivals are schedule-bunched (under-estimates queues) | Dispersion index of weekly counts vs history; `replay` mode bypasses |
| A-03 | Vessel class iid categorical; moves per call depend on class only | `demand.vessels` | Parsimony | Correlation class-route-moves ignored | Compare moves distribution KS |
| A-04 | Container attributes (flow, type, size, mode) iid Bernoulli/categorical | `demand.containers` | No per-customer data | Clustering of reefers/DG on one vessel | Sensitivity on shares |
| A-05 | QC moves iid lognormal; no gantry travel, bay sequencing, stowage/twist-lock, crane interference beyond `max_cranes` | `quay_process` | Moves interchangeable at planning granularity | Overstates productivity in crowded bays | Compare net moves/crane-h to history |
| A-06 | Berths are fixed discrete segments; one vessel each; no shifting; no continuous-quay allocation | `Berth`, berth policies | Matches most terminals' operating practice | Misses LOA-dependent quay packing | Extension: berth clusters |
| A-07 | Tide = sinusoid + noise; draft check `draft + UKC <= depth + tide` | `Berth.can_host`, weather | Tidal-port first order | Real tides need harmonic tables | `environment.tide`; replace by table |
| A-08 | Pilots/tugs are labor roles acquired at (un)berthing; no tug routing | `vessel_process`, `labor` | Enables pilot/tug strike scenarios | Tug positioning ignored | Calibrate headcount |
| A-09 | Yard = block-level TEU capacity; rehandles drawn from occupancy-dependent binomial; no 3-D stack, no per-container position planning | `YardBlock` | 3-D stacking multiplies parameters (gist §10.3) | Rehandles/RTG time biased | Compare shuffle ratio; relax: stack model |
| A-10 | ITV pooled, greedy dispatch, speed iid, distances = detour x Manhattan; no traffic interaction, charging or breakdown-blocking | `transport_process`, `topology` | Typical DES abstraction | Congestion underestimated at high ITV density | ITV utilisation vs history |
| A-11 | RTG assigned to a block; no inter-block RTG moves | `YardBlock` | Simplicity | Overstates blockage when one RTG fails | Config `rtgs` per block |
| A-12 | Gate lanes = M/G/c servers; no road queue beyond gate; walk-in or appointment arrivals from table | `gate_process` | Gate is local bottleneck | External road congestion missing | Event `road_congestion` via arrivals jitter |
| A-13 | Customs = hold probability + release delay; inspections are pure delay, not a resource | `demand.containers`, `yard_process` | Little data | Customs capacity effects lost | `customs` selector reserved |
| A-14 | Rail fixed timetable; loading rate constant; overflow rolls to next train | `rail_process` | Timetables are contractual | Train delays propagate | Rail KPIs vs history |
| A-15 | TTF exponential (operating clock default), repair lognormal, independent across units except `common_cause` | `failures` | Memoryless standard | Ageing/wear-out (use Weibull) | KS/shape test in `calibration.fit.fit_failure_models` |
| A-16 | Labor = headcount per role per shift, binomial absenteeism, no skills matrix or individual identities | `labor` | Role-level data availability | Cross-skill substitution missing | Calibrate absenteeism |
| A-17 | Weather = hourly AR(1) wind + storm pulses; cyclone is a scheduled event, not generated | `weather` | Separates routine from extreme | Climate non-stationarity | Replay mode with observed series |
| A-18 | Concurrent constraints: capacity = min, productivity = product, DOWN dominates | `StatefulResource` | Simple, order-independent | Non-multiplicative interactions | Unit test; document per scenario |
| A-19 | Interrupted work resumes with remaining time; optional `work_loss_fraction` | `StatefulResource`, workers | Preempt-resume is standard | Lost cycles on storm | Param sweep |
| A-20 | Steady-state runs truncate warm-up (MSER-5); disruption runs analysed as transients | `analysis.warmup`, `run.mode` | Gist §7 | Initialisation bias | Welch plot in report |
| A-21 | CRN: streams keyed (seed, replication, purpose, entity id); volume changes by nested thinning | `rng`, `demand` | Gist §2.4 | Scenario diffs contaminated by noise | `test_determinism_and_crn.py` |
| A-22 | Constant cost rates, nominal currency, flat revenue/TEU; NPV with constant annual benefit | `economics`, `finance` | Decision-support first cut | Tariff/price dynamics ignored | Sensitivity on rates |
| A-23 | Emissions via fuel-at-anchor t/h and fixed factors | `kpis.environment` | Optional KPI | Order-of-magnitude only | Label as indicative |
| A-24 | Synthetic generator output is a development stand-in for real history | `data.generator` | No data yet (Phase 0) | **Any decision made on synthetic parameters is invalid** | Report banner "NOT VALIDATED" until Phase 8 |
| A-25 | Vessel balks/diverts after `max_wait_before_divert_h` | `vessel_process` | Needed to avoid infinite queues | Diversion threshold arbitrary | Calibrate / sensitivity |
| A-26 | Right-censored items (still waiting/in yard at horizon) flagged, excluded from dwell, included in wait-so-far | KPIs | Avoid survivorship bias | Biases p95 low if ignored | `n_censored` reported |
| A-27 | Replications independent via SeedSequence spawn; percentiles reported both pooled and per-rep | `metrics.aggregate` | Valid CIs | Mixed definitions confuse comparisons | Documented in report |
| A-28 | `container_scale<1` shrinks moves for speed; invalidates absolute productivity/utilisation | `demand`, config | Dev speed | Wrong utilisation => wrong bottleneck | Validation warns; calibrated runs require 1.0 |
| A-29 | Single terminal, single berth-side; no yard-to-yard transfers, no empty-depot network | scope | Gist scope | Empty repositioning scenarios approximate | `empty_share`, `inland depot` event |
