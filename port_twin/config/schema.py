"""Typed, validated configuration schema (single source of truth). Gist §3, §8; Phase 1.

Rules: every random quantity is a ``Quantity`` (float constant OR ``DistSpec``); units are in field names;
no behaviour may depend on a code default that is not declared here (gist §10.9). ``extra='forbid'``
makes typos fail before the run starts. Cross-field checks live in ``config.validation``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# ---------------------------------------------------------------- distributions
class NonHomogeneous(_Base):
    """Time-varying rate multipliers for arrival processes (thinning, A-02)."""

    weekly_profile: Optional[List[float]] = None  # 7 values, Monday first, mean ~1
    daily_profile: Optional[List[float]] = None  # 24 values


class DistSpec(_Base):
    """Declarative distribution; parameters used depend on ``dist`` (see distributions.factory)."""

    dist: Literal["constant", "uniform", "triangular", "normal", "lognormal", "gamma",
                  "weibull", "exponential", "empirical"]
    value: Optional[float] = None
    mean: Optional[float] = None
    cv: Optional[float] = None
    sd: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    mode: Optional[float] = None
    shape: Optional[float] = None
    scale: Optional[float] = None
    file: Optional[str] = None  # empirical: CSV path
    column: Optional[str] = None
    nonhomogeneous: Optional[NonHomogeneous] = None


Quantity = Union[float, DistSpec]


# ---------------------------------------------------------------- run
class RunCfg(_Base):
    """Run control."""

    horizon_h: float
    warmup_h: float = 0.0
    seed: int = 42
    replications: int = 30
    time_unit: Literal["h"] = "h"
    mode: Literal["steady_state", "transient"] = "steady_state"  # transient: no warm-up truncation (A-20)
    start_weekday: int = 0  # 0=Monday; anchors weekly profiles (A-01)


# ---------------------------------------------------------------- topology
class BerthCfg(_Base):
    """Berth segment (A-06)."""

    id: str
    length_m: float
    depth_m: float
    cranes: int
    max_cranes: int = 4
    x_m: float = 0.0
    y_m: float = 0.0


class YardBlockCfg(_Base):
    """Yard block (A-09)."""

    id: str
    bays: int
    rows: int
    tiers: int
    rtgs: int = 2
    reefer_slots: int = 0
    dg_allowed: bool = False
    x_m: float = 0.0
    y_m: float = 0.0


class GateCfg(_Base):
    """Gate complex (A-12)."""

    lanes_in: int
    lanes_out: int
    open_hours: Optional[List[List[float]]] = None  # [[start_h_of_day, end_h_of_day], ...]; None = 24/7
    x_m: float = 0.0
    y_m: float = 0.0


class RailCfg(_Base):
    """Rail yard (A-14)."""

    tracks: int
    reach_stackers: int
    train_capacity_teu: int = 90
    x_m: float = 0.0
    y_m: float = 0.0


class SystemCfg(_Base):
    """Non-physical dependency (TOS, customs system, power) whose outage degrades ``serves`` (A-18)."""

    id: str
    serves: List[str]  # selectors, e.g. ["itv:*", "gate", "qc:*"]
    fallback_factor: float = 0.3  # rate factor while degraded (manual fallback; applied as productivity)


class TopologyCfg(_Base):
    """Physical layout and fleet sizes."""

    berths: List[BerthCfg]
    yard_blocks: List[YardBlockCfg]
    gate: GateCfg
    rail: RailCfg
    itv_count: int
    anchorage_capacity: Optional[int] = None  # None = unlimited
    systems: List[SystemCfg] = Field(default_factory=list)
    detour_factor: float = 1.3  # road distance = detour * Manhattan(coords) (A-10)


# ---------------------------------------------------------------- demand
class VesselClassCfg(_Base):
    """Vessel class."""

    share: float
    loa_m: float
    draft_m: float
    moves_per_call: Quantity
    max_cranes: int
    waiting_priority: int = 2


class FlowSplit(_Base):
    """Container flow shares (A-04); each group must sum to 1."""

    import_share: float
    export_share: float
    transshipment_share: float
    truck_share: float  # inland mode for import/export; remainder rail
    reefer_share: float
    dangerous_share: float
    empty_share: float
    size_40ft_share: float = 0.6


class DemandCfg(_Base):
    """Demand model (A-02..A-04)."""

    mode: Literal["stochastic", "replay"] = "stochastic"
    replay_dir: Optional[str] = None  # replay: CSVs from generator / real history
    volume_scale: float = 1.0  # thinning/duplication factor (CRN-safe, A-21)
    vessel_interarrival_h: Optional[Quantity] = None  # required when mode=stochastic (validation)
    vessel_delay_h: Quantity = 0.0
    vessel_classes: Dict[str, VesselClassCfg]
    flows: FlowSplit
    import_dwell_h: Quantity
    export_dwell_h: Quantity
    transshipment_dwell_h: Quantity
    customs_hold_prob: float = 0.0
    customs_hold_h: Quantity = 0.0
    truck_arrival_jitter_h: Quantity = 0.0
    train_interval_h: float = 12.0
    container_scale: float = 1.0  # <1 only for fast dev runs (A-28)
    max_wait_before_divert_h: Optional[float] = None  # A-25


# ---------------------------------------------------------------- service
class ServiceCfg(_Base):
    """Productivities and their distributions (units in names)."""

    quay_crane_move_time_min: Quantity
    rtg_move_time_min: Quantity
    itv_speed_m_per_min: Quantity
    reach_stacker_move_time_min: Quantity
    gate_service_min: Quantity
    rail_load_rate_teu_per_h: Quantity
    berthing_time_h: Quantity
    unberthing_time_h: Quantity
    rehandle_model: Literal["occupancy_linear", "none"] = "occupancy_linear"  # A-09
    rehandle_prob_at_full: float = 0.35
    dual_cycle: bool = False
    export_cutoff_h_before_etd: float = 4.0


# ---------------------------------------------------------------- reliability
class EquipReliability(_Base):
    """Failure/repair/maintenance parameters for one equipment type (A-15)."""

    mtbf_h: Quantity
    mttr_h: Quantity
    clock: Literal["operating", "calendar"] = "operating"
    maintenance_interval_h: Optional[float] = None
    maintenance_duration_h: float = 0.0
    aging_factor_per_year: float = 0.0


class CommonCauseCfg(_Base):
    """One fault grounding a whole class."""

    equipment_type: str
    rate_per_h: float
    duration_h: Quantity
    fraction_affected: float = 1.0


class ReliabilityCfg(_Base):
    """Reliability by type: QC, RTG, ITV, RS."""

    by_type: Dict[str, EquipReliability]
    common_cause: List[CommonCauseCfg] = Field(default_factory=list)
    spare_parts_delay_h: Quantity = 0.0
    work_loss_fraction: float = 0.0  # A-19


# ---------------------------------------------------------------- labor
class ShiftCfg(_Base):
    """Shift pattern."""

    start_h: float
    length_h: float


class LaborCfg(_Base):
    """Labor model (A-16)."""

    shifts: List[ShiftCfg]
    headcount: Dict[str, int]  # roles: qc_operator, rtg_operator, itv_driver, rs_operator, gate_clerk, pilot, tug_crew
    absenteeism_rate: float = 0.04
    overtime_max_h_per_shift: float = 0.0
    overtime_premium: float = 1.5
    productivity_by_role: Dict[str, float] = Field(default_factory=dict)  # go-slow handled via events


# ---------------------------------------------------------------- environment
class WeatherCfg(_Base):
    """Weather generation (A-17)."""

    model: Literal["stochastic", "replay"] = "stochastic"
    replay_file: Optional[str] = None
    wind_mean_ms: float = 6.0
    wind_ar1: float = 0.95
    wind_sd_ms: float = 0.8
    storm_rate_per_day: float = 0.15
    storm_duration_h: Quantity = 6.0
    storm_wind_amp_ms: Quantity = 14.0
    rain_gamma_shape: float = 2.0
    rain_gamma_scale: float = 2.0


class TideCfg(_Base):
    """Tide / draft window (A-07)."""

    amplitude_m: float = 0.0
    period_h: float = 12.42
    phase_h: float = 0.0
    under_keel_clearance_m: float = 0.5
    surge_noise_sd_m: float = 0.0


class EnvironmentCfg(_Base):
    """Operating thresholds."""

    weather: WeatherCfg
    tide: TideCfg = TideCfg()
    qc_stop_wind_ms: float = 20.0
    rtg_stop_wind_ms: float = 22.0
    resume_hysteresis_ms: float = 2.0
    itv_slow_visibility_km: float = 1.0
    itv_slow_factor: float = 0.6
    vessel_min_visibility_km: float = 0.5
    rain_gate_slow_mm_h: float = 8.0
    rain_gate_slow_factor: float = 0.8
    heat_reefer_factor: float = 1.0


# ---------------------------------------------------------------- policies / events / costs
class PolicySpec(_Base):
    """Strategy name (registry key) + parameters."""

    name: str
    params: Dict[str, Any] = Field(default_factory=dict)


class PoliciesCfg(_Base):
    """One strategy per decision (Phase 5)."""

    berth_allocation: PolicySpec
    crane_assignment: PolicySpec
    yard_allocation: PolicySpec
    dispatching: PolicySpec
    maintenance: PolicySpec = PolicySpec(name="preventive")
    gate_appointment: PolicySpec = PolicySpec(name="none")


class ActionCfg(_Base):
    """Primitive disruption action (gist §4 item 4)."""

    action: Literal["close", "degrade", "slow_down", "remove_capacity", "add_demand"]
    target: str  # selector, see disruptions.selectors
    capacity_factor: Optional[float] = None
    productivity_factor: Optional[float] = None
    units: Optional[int] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class RepeatCfg(_Base):
    """Recurring event."""

    every_h: Quantity
    count: Optional[int] = None


class EventCfg(_Base):
    """Scheduled shock. ``type`` selects a template from configs/event_templates.yaml unless ``actions`` given."""

    name: str
    type: str
    start_h: Quantity
    duration: Quantity
    affects: List[str] = Field(default_factory=list)
    capacity_factor: Optional[float] = None
    productivity_factor: Optional[float] = None
    recovery_ramp_h: float = 0.0
    probability: float = 1.0  # Monte Carlo risk analysis
    actions: Optional[List[ActionCfg]] = None
    repeat: Optional[RepeatCfg] = None
    params: Dict[str, Any] = Field(default_factory=dict)


class CostsCfg(_Base):
    """Economics (A-22)."""

    vessel_waiting_cost_per_h: Dict[str, float]
    truck_waiting_cost_per_h: float
    revenue_per_teu: float
    labor_cost_per_h: Dict[str, float]
    equipment_hourly_cost: Dict[str, float]
    energy_cost_per_move: float
    fuel_at_anchor_t_per_h: Dict[str, float] = Field(default_factory=dict)
    fuel_price_per_t: float = 0.0
    co2_t_per_t_fuel: float = 3.17
    co2_price_per_t: float = 0.0
    penalty_per_vessel_delay_h: float = 0.0
    penalty_threshold_h: float = 0.0
    overtime_premium: float = 1.5  # multiplier on labor_cost_per_h for overtime worker-hours
    capex: Dict[str, float] = Field(default_factory=dict)  # e.g. {"berth": 5e7}
    capex_life_years: float = 20.0
    discount_rate: float = 0.08
    analysis_horizon_years: float = 20.0


class SimConfig(_Base):
    """Root config. Scenario overlays are merged on the dict form then re-validated into this model."""

    schema_version: str = SCHEMA_VERSION
    name: str = "baseline"
    description: str = ""
    assumptions: List[str] = Field(default_factory=list)  # IDs from docs/ASSUMPTIONS.md relied upon
    run: RunCfg
    topology: TopologyCfg
    demand: DemandCfg
    service: ServiceCfg
    reliability: ReliabilityCfg
    labor: LaborCfg
    environment: EnvironmentCfg
    policies: PoliciesCfg
    events: List[EventCfg] = Field(default_factory=list)
    costs: CostsCfg


# ---------------------------------------------------------------- scenario files
class SweepCfg(_Base):
    """Parameter sweep (Phase 6)."""

    method: Literal["grid", "lhs"] = "grid"
    parameters: Dict[str, Union[List[Any], Dict[str, Any]]]  # path -> list | {min,max}; ints stay ints
    n_samples: Optional[int] = None  # lhs only
    sweep_seed: int = 0


class ScenarioCfg(_Base):
    """Scenario file: only differences from ``extends`` (gist §3.3)."""

    name: str
    extends: str = "baseline"
    mode: Literal["single", "sweep", "compound"] = "single"
    description: str = ""
    overrides: Dict[str, Any] = Field(default_factory=dict)
    compose: List[str] = Field(default_factory=list)  # compound: scenario names applied in order
    sweep: Optional[SweepCfg] = None
    assumptions: List[str] = Field(default_factory=list)  # per-scenario assumptions (gist §10.8)
