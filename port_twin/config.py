"""Configuration dataclasses and loading/validation for the terminal twin."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class GeneratorConfig:
    """Parameters of the synthetic data generator (working implementation).

    Attributes:
        seed: RNG seed; identical seed => identical dataset.
        horizon_days: length of the generated schedule.
        n_berths: number of berths.
        vessels_per_day: mean Poisson arrival rate of vessels.
        container_scale: multiplier applied to real-world move counts so
            simulations stay fast (0.15 => ~150 moves for a 1000-move call).
        n_yard_blocks: number of yard blocks.
        qc_per_berth: quay cranes installed per berth.
        n_itv: internal transport vehicles (terminal trucks).
        n_rs: reach stackers.
        gate_lanes_in / gate_lanes_out: gate lanes per direction.
        rail_tracks: number of rail tracks at the rail yard.
    """
    seed: int = 42
    horizon_days: int = 14
    n_berths: int = 4
    vessels_per_day: float = 2.5
    container_scale: float = 0.15
    n_yard_blocks: int = 12
    qc_per_berth: int = 3
    n_itv: int = 24
    n_rs: int = 4
    gate_lanes_in: int = 6
    gate_lanes_out: int = 6
    rail_tracks: int = 2


@dataclass
class CostConfig:
    """Economic parameters (currency units; hours; per-unit)."""
    vessel_waiting_cost_per_h: Dict[str, float] = field(default_factory=lambda: {
        "feeder": 1500.0, "panamax": 4000.0, "neopanamax": 9000.0})
    truck_waiting_cost_per_h: float = 60.0
    revenue_per_teu: float = 180.0
    labor_cost_per_h: float = 45.0
    energy_cost_per_move: float = 3.5
    capex_per_berth: float = 50_000_000.0
    capex_amortization_years: float = 20.0


@dataclass
class SimConfig:
    """Top-level simulation configuration (mirrors config/baseline.yaml).

    Attributes:
        seed, horizon_h, warmup_h, data_dir: see yaml.
        policies: policy-name registry keys per decision type.
        enable: feature flags for disruptions/labor.
        overrides: free-form dict of parameter overrides applied on top of
            data/raw/parameters.json (used by scenarios).
        costs: CostConfig.
    """
    seed: int = 42
    horizon_h: float = 336.0
    warmup_h: float = 24.0
    data_dir: str = "data/raw"
    policies: Dict[str, str] = field(default_factory=dict)
    enable: Dict[str, bool] = field(default_factory=dict)
    overrides: Dict[str, float] = field(default_factory=dict)
    costs: CostConfig = field(default_factory=CostConfig)


def load_config(path: str) -> SimConfig:
    """Load a YAML file into a SimConfig.

    Steps: parse YAML with pyyaml; map keys onto SimConfig/CostConfig; unknown
    keys raise ValueError; call validate_config before returning.
    """
    raise NotImplementedError


def validate_config(cfg: SimConfig) -> None:
    """Raise ValueError if cfg is inconsistent.

    Checks: horizon_h > warmup_h >= 0; data_dir exists; policy names are known
    to the policy registry; all cost values >= 0.
    """
    raise NotImplementedError
