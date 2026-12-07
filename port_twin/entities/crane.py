"""Legacy quay-crane entity (kept for compatibility; see entities.equipment for the twin version)."""
from __future__ import annotations

import numpy as np
import simpy

from port_twin.data.schemas import EquipmentSpec


class QuayCrane:
    """Quay crane (QC).

    Attributes: spec (EquipmentSpec); berth_id; resource (simpy.Resource cap 1);
    state in {'idle','working','broken','maintenance','weather_stop','no_operator'};
    moves_done (int); busy_time_h, down_time_h (float).
    """

    # Lognormal CV for move durations (A-04).
    _MOVE_CV = 0.2

    def __init__(self, spec: EquipmentSpec):
        """Store spec; state 'idle'; counters 0."""
        self.spec = spec
        self.berth_id: str | None = None
        self.resource: simpy.Resource | None = None
        self.state = "idle"
        self.moves_done = 0
        self.busy_time_h = 0.0
        self.down_time_h = 0.0

    def attach(self, env: simpy.Environment) -> None:
        """Create simpy.Resource(env, 1)."""
        self.resource = simpy.Resource(env, 1)

    def move_duration_h(self, rng: np.random.Generator) -> float:
        """Sample one container-move duration (hours) via the passed numpy Generator.

        Mean = 1/spec.rate_per_h, lognormal with CV 0.2.
        """
        import math

        mean_h = 1.0 / self.spec.rate_per_h
        sigma = math.sqrt(math.log(1.0 + self._MOVE_CV ** 2))
        mu = math.log(mean_h) - sigma * sigma / 2.0
        return float(rng.lognormal(mu, sigma))

    def is_operational(self) -> bool:
        """True iff state in {'idle','working'}."""
        return self.state in {"idle", "working"}