"""Internal transport vehicle (ITV / terminal truck)."""
import numpy as np

from port_twin.data.schemas import EquipmentSpec

# Legacy fixed factors documented on the method (see also environment.itv_slow_* config for the twin path).
_SLOW_VISIBILITY_KM = 1.0
_SLOW_FACTOR = 0.6
_NOISE_CV = 0.05


class TerminalTruck:
    """ITV moving containers between quay, yard, gate and rail.

    Attributes: spec; state in {'idle','to_pickup','loaded','broken','maintenance','no_driver'};
    location (str node id: berth id, block id, 'gate', 'rail'); busy_time_h; km_driven.
    """

    def __init__(self, spec: EquipmentSpec):
        """Start idle and unlocated with zero counters."""
        self.spec = spec
        self.state = "idle"
        self.location: str | None = None
        self.busy_time_h = 0.0
        self.km_driven = 0.0

    def travel_time_h(self, distance_m: float, visibility_km: float = 10.0,
                      rng: np.random.Generator | None = None) -> float:
        """Distance / speed; 0.6x speed factor below 1 km visibility; optional N(1, 0.05) noise.

        ``spec.rate_per_h`` is metres/minute.
        """
        speed_m_per_min = self.spec.rate_per_h  # schema: m/min despite the name
        if visibility_km < _SLOW_VISIBILITY_KM:
            speed_m_per_min *= _SLOW_FACTOR
        mean_h = distance_m / speed_m_per_min / 60.0
        if rng is not None:
            mean_h *= float(rng.normal(1.0, _NOISE_CV))
        self.km_driven += distance_m / 1000.0
        return mean_h