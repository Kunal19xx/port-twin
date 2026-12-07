# Scenario catalog -> mechanism (gist §5). "Gap" = needs a documented extension, stated honestly.

| Scenario | Mechanism (config only) | Status |
| --- | --- | --- |
| Volume +-x%, seasonal peak | `demand.volume_scale`, `nonhomogeneous` profile | covered |
| Diverted-competitor surge | event `demand_surge` (`add_demand`) | covered |
| Vessel size mix / alliance reshuffle | `demand.vessel_classes.*.share`, `interarrival` | covered |
| Bunched arrivals / delay variance | `vessel_delay_h` dist, empirical file | covered |
| More transshipment / reefer / DG / empties | `demand.flows.*` | covered |
| Import-export imbalance, tariff shock | `flows.import_share/export_share`, `volume_scale` | covered |
| Add/remove/lengthen berth, deepen | `topology.berths` ops | covered |
| Extra QCs | `berths[id].cranes` | covered |
| Yard blocks, stacking height, reefer slots | `topology.yard_blocks` | covered |
| Gate lanes, TAS, hours | `gate.lanes_*`, `open_hours`, `policies.gate_appointment` | covered |
| Rail track/longer trains | `rail.tracks`, `train_capacity_teu` | covered |
| Automation (ASC/AGV) | per-type `service`/`reliability` overrides | partial: no new equipment class; model as RTG/ITV with new rates |
| Construction removing capacity | event `construction` | covered |
| Fleet size, ageing, common-cause, spares | `itv_count`, `aging_factor_per_year`, `common_cause`, `spare_parts_delay_h` | covered |
| Maintenance policy | `policies.maintenance` | covered |
| Strikes (any sector), go-slow, overtime ban | events `labor_strike`/`go_slow` on `labor:<role>`; `overtime_max_h_per_shift: 0` | covered; customs/trucker/rail strikes need those roles: truckers via gate arrivals event, customs via `customs` selector (partial) |
| Absenteeism spike, shifts, training | `absenteeism_rate`, `shifts`, `productivity_by_role` | covered |
| Cyclone, storm, fog, wind, rain, tide/drought | events + `environment.*` thresholds, `tide` | covered |
| Flood damaging yard, heat wave | event `close`/`slow_down` on blocks; `heat_reefer_factor` | partial: no asset-damage/repair-cost model |
| Earthquake/tsunami warning | `port_closure` | covered |
| Climate scenarios | `weather.storm_rate_per_day`, wind params | covered |
| Rail/road/customs disruption | `rail_closure`, `customs_delay`, gate arrivals jitter | covered (road network = A-12 limit) |
| Inland depot full / empty shortage | `empty_share`, dwell dist, `max` yard policy | partial: no depot model (A-29) |
| Canal closure, neighbour port closure | arrival delay shift + `demand_surge` | covered |
| Cyberattack / IT / power | `topology.systems` + `system_outage` | covered |
| Fire / grounding closing berth/block | `fire_incident` close | covered |
| Pandemic restrictions | `absenteeism_rate`, productivity, customs delay | covered |
| Policy rules | `policies.*` names + params | covered |
| Fuel/wage/carbon/capex/penalties | `costs.*` | covered |
| Analysis modes | `experiments/*` | stubbed, planned Phase 7 |
