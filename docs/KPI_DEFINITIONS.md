# KPI definitions
Authoritative source is `KPIDefinition` objects in `metrics/kpis/*` (this table must be regenerated from them).
All KPIs: computed from event log + state intervals only; window = post-warm-up (steady) or full run (transient);
reported as mean, median, p95, t-CI across replications; undefined => NaN, never 0.

| Group | KPIs (see gist §6 for the full list) | Key definition |
| --- | --- | --- |
| Vessel/berth | wait mean/p95/max, turnaround, service, berth util, queue peak, diverted, productivity | wait = berth_start - arrival; util = occupied/available (closure & maintenance excluded) |
| Quay | util, idle by reason, gross/net moves per crane-h, downtime by cause | net excludes blocked time |
| Yard | occupancy avg/peak, time >85%, dwell, rehandles/move, RTG util | dwell excludes censored (A-26) |
| Transport | ITV util, empty ratio, job wait, crane-wait-for-ITV | empty ratio = empty_m/total_m |
| Gate | wait, turnaround, queue, lane util, compliance | turnaround = gate_out - gate_in |
| Rail | dwell, delay, rolled, track util | |
| Throughput | TEU/day, vs design capacity, backlog | |
| Labor | util, overtime h, shortfall h | |
| Resilience | peak queue/backlog, lost TEU, recovery time, AUC deviation, next bottleneck | paired vs baseline same seed |
| Economics | delay cost, truck wait cost, opex, revenue, margin, penalties, capex, NPV, payback, cost/TEU | A-22 |
| Environment | fuel, CO2/TEU, idling | A-23 |
| Health | conservation violation, log completeness, convergence, runtime/memory | |
