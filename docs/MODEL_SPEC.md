# The model in mathematical terms

This document states what the simulation *is*, mathematically: the experiment goal, the world
(state space and objects), the stochastic processes that drive it, how disruptions are simulated,
and how measurements are defined. It is the formal counterpart of `docs/ASSUMPTIONS.md`
(informal assumption register) and `docs/IMPLEMENTATION_GUIDE.md` (build order).
Notation is normative: code must implement exactly these definitions.

---

## 1. Experiment goal

Let $\theta$ denote any output KPI of the terminal model under configuration $c$
(baseline or scenario overlay $c = c_0 \oplus \Delta$). The four questions we answer with the model:

1. **Estimation.** For the baseline $c_0$, estimate $\mathbb{E}[\theta]$ and its uncertainty
   (t confidence interval over $R$ independent replications).
2. **Comparison (resilience / what-if).** For a scenario $\Delta$, estimate the *paired* difference
   $d = \theta(c_0) - \theta(\Delta)$ under common random numbers (same seed, same replication index),
   and report effect size, not just a p-value.
3. **Design.** Find the minimal infrastructure change $\Delta$ (cranes, berths, lanes, blocks)
   such that $\theta$ meets a target, with capex/NPV computed from the config diff.
4. **Calibration.** Choose unobservable parameters $\phi$ so that simulated KPIs match a hold-out
   history: $\min_\phi \; w^\top \big| \hat\theta(c_0,\phi) - \theta^{\text{hist}} \big| / \theta^{\text{hist}}$,
   never touching hold-out data.

Everything below serves these four operations. A result is *decision-grade* only after Phase 8
validation; on synthetic inputs every report carries **NOT VALIDATED** (A-24).

---

## 2. The world: state space and objects

The system is a **discrete-event stochastic process** on a fixed topology. Time is in hours,
$t \ge 0$, with $t=0$ = Monday 00:00 + `start_weekday` (A-01).

### 2.1 Exogenous (given, never endogenous)

| Object | Mathematical description | Assumptions |
| --- | --- | --- |
| Topology | berths $B_i$ (length, depth), yard blocks $Y_j$ (bays·rows·tiers = TEU capacity), gate lanes, rail tracks, coordinates $x,y$ | A-06, A-09 |
| Vessels | class $K \sim$ Cat(share), moves per call $M \mid K \sim \text{Dist}$, interarrival = NHPP | A-02, A-03 |
| Containers | flow $F \sim$ Cat(import/export/transship), type $T$ (dry/reefer/DG/empty), size (20/40 ft ⇒ 1/2 TEU), iid Bernoulli/categorical | A-04 |
| Trains | deterministic timetable every `train_interval_h`; capacity `train_capacity_teu` | A-14 |
| Trucks | one visit per truck-mode container; arrival = appointment + jitter | A-12 |
| Weather | wind AR(1), storm pulses, tide sinusoid | A-07, A-17 |

### 2.2 Endogenous (simulation state)

- **Vessel** $v$: status in {scheduled, anchorage, berthing, working, completed, departed, diverted};
  timestamps $t^{arr}, t^{berth}, t^{svc0}, t^{svc1}, t^{dep}$ with the ordering constraint
  $t^{arr} \le t^{berth} \le t^{svc0} \le t^{svc1} \le t^{dep}$ (an invariant, `verification/invariants.py`).
- **Container** $c$: location $\ell(c) \in \{$vessel, quay, ITV, yard, gate, train, departed$\}$ with a
  legal-transition table (vessel→quay→ITV→yard, etc.); conservation is enforced
  (every container is in exactly one location; in = out + in-yard + pending at horizon).
- **Resources** (all of them): each is a `StatefulResource` = base capacity $N$ servers plus a set of
  active **constraints** (Section 3). Quay cranes, RTGs, ITVs, reach stackers, berths, gate lanes,
  rail tracks, labor roles (`labor:<role>`), and non-physical systems (`system:<id>`) are the *same*
  object mathematically — this is ADR-0002.
- **Labor pool**: per role $r$ and shift $s$, available headcount
  $H_{r,s} \sim \text{Binomial}(n_r, 1 - a)$ with absenteeism rate $a$ (A-16).

### 2.3 Randomness (the CRN contract, A-21, A-27)

All randomness derives from named streams. For replication $r$ with root seed $S$:

$$\text{seed}_r = \text{SeedSequence}(S).\text{spawn}(R)[r], \qquad
G_{\text{name}} = \text{Generator}\big(\text{SeedSequence}(\text{entropy}=[\text{seed}_r,\ r],\ \text{spawn\_key}=(\text{blake2b64}(\text{name}),))\big)$$

Stream names encode **purpose and entity, never the scenario** (`demand.vessel.17`, `failure.QC3`,
`service.QC3`, `weather.wind`, `event.cyclone_alpha`, `policy.berth`). Consequences:

- **Reproducibility:** same $(S, r, \text{name})$ ⇒ identical stream regardless of creation order.
- **CRN:** two configs sharing an entity share its draws; adding a berth or a strike event cannot
  shift `demand.vessel.k` draws, so paired differences contain no sampling noise from the demand side.
- **Volume scaling is thinning, not resampling:** scale $s<1$ keeps vessel $k$ iff $u_k < s$ with
  $u_k \sim \text{U}(0,1)$ from `demand.vessel.k`; $s>1$ duplicates $\lfloor s \rfloor$ copies plus one
  thinned copy. A ±25% scenario therefore nests exactly inside the baseline.

---

## 3. Disruptions: one mechanism

Any shock (cyclone, strike, breakdown, rain, maintenance, cyber outage) is a **Constraint** on a
resource:

$$\text{Constraint} = (\text{source},\ \text{cause},\ cf \in [0,1],\ pf \in (0,1])$$

where $cf$ = fraction of servers usable, $pf$ = service-rate multiplier. With a set of simultaneously
active constraints $C$ on one resource, the combination rule (A-18) is

$$cf^{\text{eff}} = \min_{c \in C} cf_c, \qquad pf^{\text{eff}} = \prod_{c \in C} pf_c, \qquad
\text{state} = \begin{cases}\text{DOWN} & cf^{\text{eff}} = 0\\ \text{DEGRADED} & cf^{\text{eff}} < 1\\ \text{AVAILABLE} & \text{else}\end{cases}$$

min/product makes the rule order-independent and lets events compose arbitrarily
(compound scenarios are just overlapping constraint sets). A disruption event $e$ is a timed function:

$$e: \; \text{start} \sim \text{Dist} \to \text{apply actions to targets}(e.\text{affects}) \to
\text{wait duration} \to \text{revert with ramp } r \ (\text{linear recovery of } cf \to 1 \text{ over } r \text{ hours})$$

Interruption (A-19): work in progress is preempted and resumes with remaining time (optionally losing
`work_loss_fraction`); queued work simply waits. New disruption *types* need only a template in
`configs/event_templates.yaml` mapping a type to the five primitives
{close, degrade, slow_down, remove_capacity, add_demand}.

---

## 4. Stochastic processes driving the sim

### 4.1 Distributions

Every random quantity is either a constant or a `DistSpec` (declarative). Parametric families
(parameterised by mean/cv where natural):

| Family | Parameters | Notes |
| --- | --- | --- |
| constant | $v$ | consumes **no** randomness (keeps streams aligned) |
| uniform | $a, b$ | |
| triangular | $a, m, b$ | |
| (truncated) normal | $\mu, \sigma, a, b$ | inverse-CDF truncation, not clip |
| lognormal | $\mu_m, cv$ | $\sigma^2 = \ln(1+cv^2),\; m = \ln \mu_m - \sigma^2/2$ |
| gamma | shape $k$, scale $\theta$ (or $\mu_m, cv$) | $k = 1/cv^2,\ \theta = \mu_m cv^2$ |
| weibull | $k, \lambda$ | ageing failure models |
| exponential | $\mu_m$ | $cv = 1$ |
| empirical | CSV file | inverse-ECDF with linear interpolation; file hash enters `config_hash` |

Truncated families must truncate (inverse-CDF), never clip, to avoid probability mass at the boundary.

### 4.2 Vessel arrivals — non-homogeneous Poisson process

Baseline: renewal process with exponential gaps of mean $\bar\tau$. With a rate profile
$\lambda(t) = \lambda_0 \cdot w(\text{weekday}(t)) \cdot d(\text{hour}(t))$ we sample via
**Lewis–Shedler thinning**: generate candidate gaps from the rate $\lambda_0 \cdot \max_t w\! \cdot\! d$,
accept candidate at time $t$ with probability $\lambda(t)/(\lambda_0 \max w d)$. The thinning draw is
made from the arrival stream so acceptance decisions never touch other streams (CRN).
Delay to actual arrival: $\Delta \sim \text{Dist}(\texttt{vessel\_delay\_h})$, may be negative (early).

### 4.3 Service processes

Each move/job duration is sampled from its config distribution and then divided by the effective
productivity of the executing resource:

$$T_{\text{exec}} = \frac{T_{\text{sampled}}}{pf^{\text{eff}}}$$

- Quay crane move: `quay_crane_move_time_min`; vessel service time ≈
  $\text{moves} / (\text{cranes} \cdot 60 / \bar T_{\min})$ at efficiency ~0.8 (used for planner ETD).
- RTG lift: `rtg_move_time_min` $\times (1 + \text{rehandles})$, rehandles
  $R \sim \text{Binomial}(\text{tiers}-1,\ p)$, $p = p_{\text{full}} \cdot \text{occupancy fraction}$ (A-09).
- ITV travel: distance / speed, distance $= \text{detour} \times$ Manhattan$(x,y)$ (A-10);
  speed factor 0.6 in low visibility.
- Gate: `gate_service_min` (M/G/c server per lane group).

### 4.4 Failures and maintenance — marked renewal processes

Per unit $u$ of type $\tau$: time-to-failure $TTF \sim F_{\text{mtbf}}$ (exponential by default, A-15;
operating clock = counts only time spent working, or calendar), repair
$TTR \sim \text{Lognormal}(\text{mttr}_\tau, 0.5)$, plus `spare_parts_delay_h`. Ageing:
$\text{mtbf} \leftarrow \text{mtbf} \cdot (1 - \text{aging}\cdot\text{age})$. Preventive maintenance
is scheduled by the maintenance policy (fixed interval, start when idle up to a defer bound).
Common-cause: Poisson($\text{rate}$) events grounding `fraction_affected` of a type simultaneously.
All of these enter the world as Constraints with causes `breakdown` / `maintenance` (they must not be
a separate code path).

### 4.5 Weather

Wind is AR(1): $W_{h+1} = \phi W_h + (1-\phi)\bar W + \varepsilon_h$, $\varepsilon \sim N(0, \sigma_W^2)$,
$\phi = 0.95$; storms add sinusoidal pulses of amplitude $\sim \text{U}(10, 18)$ m/s and duration
$\sim \text{U}(3, 12)$ h. Rain ~ Gamma shape pulses; visibility decreases with rain. Tide
$h_{\text{tide}}(t) = A \sin(2\pi t / 12.42)$. Operating thresholds map weather to constraints
with hysteresis: QC stops at $W \ge 20$ m/s and resumes at $< 20 - \text{hysteresis}$; RTG at 22;
ITV slows below visibility 1 km; vessel movements blocked below 0.5 km visibility.

---

## 5. Simulating an experiment (the full pipeline)

1. **Resolve config:** $c = c_0$ with scenario overlays applied in order
   (`extends` chains, `compose`, dotted-path operators set/append/remove/scale/add/merge),
   then re-validate (pydantic, `extra="forbid"` + semantic checks). Hash the merged config
   (SHA-256 of canonical JSON, excluding seed and replications) — the hash identifies the *model*.
2. **For each replication** $r = 0..R-1$:
   a. Derive $\text{seed}_r$ (Section 2.3); build `StreamFactory`.
   b. Generate demand (vessels, containers, trains, appointments) from CRN streams;
      apply `volume_scale` by thinning.
   c. Build topology → entities → `StatefulResource`s with stable ids
      (`QC<n>`, `RTG<block>_<k>`, `ITV<n>`, `B<i>`, `Y<j>`; ids stable under scenario changes).
   d. Run SimPy to horizon $H$ (`run.horizon_h`): vessel lifecycles, gate arrivals, rail visits,
      ITV dispatcher, disruption engine (events, failures, weather, maintenance), labor shift manager.
   e. Processes only **emit events**; nothing computes KPIs inline.
3. **Post-process:** compute KPIs and costs *purely* from the event log and state-interval table
   over the analysis window $[t_{\text{warmup}}, H)$ in steady-state mode, $[0, H)$ in transient
   (A-20); run invariant checks (berth exclusivity, conservation, capacity, interval integrity).
4. **Aggregate** across replications; compare paired with baseline; write report + manifest
   (config hash, git commit, package versions, data hashes).

Parallel/resumable: replications are independent given seeds; results cached by
(config hash, replication, code commit).

---

## 6. Measurement

### 6.1 Event log and state intervals (the only data KPIs may use)

The run produces:

- an **event log** $(t_k, \text{type}_k, \text{entity}_k, \text{fields}_k)$ from the closed vocabulary
  (`vessel_arrival`, `berth_start`, `qc_move`, `yard_in/out`, `rehandle`, `truck_gate_in/out`,
  `resource_state`, `breakdown_*`, `weather_stop/resume`, `disruption_*`, `labor_*`, `queue_sample`, …);
- a **state-interval table** $[(\text{entity}, \text{state}, \text{reason}, \text{cause}, t_0, t_1)]$,
  contiguous and non-overlapping per entity.

Any KPI must be computable from these alone (gist §2.5): adding a KPI never requires a new run.

### 6.2 KPI definitions (functionals of the log)

For window $\mathcal{W} = [t_0, t_1)$ and utilisation excluding planned maintenance time
$M_{\text{exc}}$ (A-26: censored items flagged, never silently dropped):

- **Vessel wait:** $\text{wait}(v) = t^{berth}_v - t^{arr}_v$; report mean / median / p95 / max;
  vessels still waiting at $H$ enter as wait-so-far with count `n_censored`.
- **Turnaround:** $t^{dep}_v - t^{arr}_v$; service: $t^{svc1}_v - t^{svc0}_v$.
- **Utilisation** of entity set $E$: $U(E) = \dfrac{\big|\bigcup_{e\in E}\{t \in \mathcal{W}: e \text{ working}\}\big|}
  {|\mathcal{W}| - |M_{\text{exc}}|} \in [0,1]$ (time-measure of working state).
- **Crane productivity:** gross moves/crane-h (all time) vs net (working only); idle time split by
  blocked reason {no_itv, no_container, no_operator, weather, breakdown, maintenance, event}.
- **Yard:** occupancy fraction per block = TEU / capacity (time-average and peak); dwell =
  $t^{yard\_out} - t^{yard\_in}$ (censored excluded and counted); shuffle ratio = rehandles / moves.
- **ITV:** utilisation; empty-travel ratio $= m_{\emptyset}/(m_{\emptyset}+m_{\text{loaded}})$.
- **Gate:** turnaround $= t^{gate\_out} - t^{gate\_in}$; wait; lane utilisation; appointment compliance.
- **Throughput:** TEU per day within $\mathcal{W}$; backlog = containers beyond target time.
- **Resilience (needs the paired baseline run, same seed):**
  - recovery time $\tau_R$ = first time after event end where $|\theta(t) - \theta^{base}(t)| \le
    \epsilon\,\theta^{base}(t)$ for `sustain_bins` consecutive bins;
  - lost TEU = $\int_{\text{event}} (\theta^{base} - \theta)\,dt$ when negative;
  - AUC of KPI deviation; `next_bottleneck` = subsystem with largest utilisation increase (cascade).

### 6.3 Statistics across replications

With $R$ independent replications and KPI sample $\theta_1.. \theta_R$:

- point estimate $\bar\theta$; 95% CI $\bar\theta \pm t_{R-1, 0.975}\, s/\sqrt R$;
  relative half-width $= \text{CI}/|\bar\theta| \le 5\%$ target (choose $R$ by the sequential rule).
- Percentiles reported both pooled and as mean-of-per-rep (which one is documented, A-27).
- **Paired comparison:** $d_i = \theta_i(\Delta) - \theta_i(c_0)$ aligned by replication index;
  report mean$(d)$, t-CI, Cohen's $d_z = \bar d / s_d$, paired-t and Wilcoxon p-values. CRN must hold,
  else the pairing is invalid (test asserts it).
- **Economics:** annualised capex $= K \cdot \dfrac{r}{1-(1+r)^{-n}}$ (capital recovery factor);
  $\text{NPV} = -K + \sum_{y=1}^{Y} \dfrac{\Delta \text{margin}_y}{(1+r)^y}$; payback $= K / \Delta\text{margin}$;
  cost components (vessel delay, truck wait, labor incl. overtime premium, energy, fuel/CO₂, penalties)
  must sum exactly to total cost (tested invariant).

### 6.4 Health checks (run-level invariants)

Berth exclusivity; vessel time ordering; container conservation (no container in two places,
legal transitions); yard capacity never exceeded; all utilisation KPIs in $[0,1]$; interval
integrity; resource usage ≤ effective capacity at every state boundary. Violations raise
`InvariantViolation` in strict mode.

---

## 7. Verification math (is the engine right?)

- **Degenerate cases:** one vessel, one berth, constant durations, everything else unconstrained ⇒
  service time $= t_{\text{berth}} + \text{moves} \cdot \bar T / \text{cranes} + t_{\text{unberth}}$ (hand-computable).
- **M/M/c berth subsystem:** with Poisson arrivals ($\lambda$), exponential berthing ($\mu$), $c$ berths,
  compare simulated $P(W>0)$ against Erlang-C
  $C(c,a) = \dfrac{a^c/c!}{\sum_{k=0}^{c-1} a^k/k! + a^c/c!\,\frac{c}{c-a}}$, $a = \lambda/\mu$,
  and $L_q, W_q$ against the M/M/c formulas ($\rho = a/c < 1$). Acceptance: within CI or 5%, 30 reps.
- **Determinism:** same seed ⇒ bit-identical event log. **CRN:** adding a berth leaves vessel
  arrivals identical (stream invariance). **Policy identity:** same policy ⇒ same events.
- **Oracle cross-check:** the berth–crane slice must reproduce `prototypes/minimal_sim.py` within CI.

---

## 8. Assumption register (what could be wrong, and where it shows)

Full register with rationale and test per item: `docs/ASSUMPTIONS.md` (A-01 … A-29).
The mathematically load-bearing ones:

| ID | Statement |
| --- | --- |
| A-02 | Arrivals = renewal/NHPP; real schedule-bunching under-estimates queues (replay mode bypasses) |
| A-05 | Moves iid; no bay sequencing / crane interference beyond `max_cranes` |
| A-09 | Yard = block capacity + occupancy-dependent binomial rehandles; no 3-D stack |
| A-10 | ITV greedy pooled dispatch; distances = detour × Manhattan; no traffic interaction |
| A-15 | TTF exponential on operating clock; independent units except common-cause |
| A-18 | Constraint combination: min capacity, product productivity, DOWN dominates |
| A-20 | Steady-state truncates warm-up (MSER-5); disruption runs analysed as transients |
| A-21 | CRN streams keyed (seed, replication, purpose, entity); volume by nested thinning |
| A-22 | Constant cost rates, flat revenue/TEU, NPV with constant annual benefit |
| A-24 | Synthetic parameters — any quantitative conclusion invalid until Phase 8 |

---

## 9. Scope exclusions (deliberate, per `docs/LIMITATIONS.md`)

No stowage/bay planning, no 3-D stack positions, no road network beyond the gate, no tug routing,
customs is a delay not a resource, no depot network, no asset-damage/repair costs, new equipment
classes only by re-parameterisation, single terminal.