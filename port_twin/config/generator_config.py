"""Parameters of the synthetic history generator (WORKING; Phase 0 stand-in for real data, see A-24)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GeneratorConfig:
    """Synthetic data generator parameters. Same seed => identical dataset.

    Attributes:
        seed: RNG seed.
        horizon_days: length of generated schedule.
        n_berths: number of berths.
        vessels_per_day: mean Poisson arrival rate.
        container_scale: multiplier on real move counts (<1 speeds up runs; distorts utilisation, see A-28).
        n_yard_blocks: yard blocks.
        qc_per_berth: quay cranes per berth.
        n_itv: internal transport vehicles.
        n_rs: reach stackers.
        gate_lanes_in: inbound gate lanes.
        gate_lanes_out: outbound gate lanes.
        rail_tracks: rail tracks.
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
