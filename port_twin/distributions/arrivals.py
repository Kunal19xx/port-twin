"""Arrival processes, incl. non-homogeneous via Lewis-Shedler thinning. Gist §3.2; A-02."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from port_twin.config.schema import NonHomogeneous
from port_twin.distributions.base import Distribution


class ArrivalProcess:
    """Generates arrival times from an inter-arrival Distribution and optional rate profile."""

    def __init__(  # noqa: E501 - signature fixed by spec
        self, interarrival: Distribution, profile: NonHomogeneous | None, start_weekday: int = 0) -> None:
        """Store inputs; precompute max profile multiplier for thinning."""
        self.interarrival = interarrival
        self.profile = profile
        self.start_weekday = int(start_weekday)
        w = list(profile.weekly_profile) if profile is not None and profile.weekly_profile else None
        d = list(profile.daily_profile) if profile is not None and profile.daily_profile else None
        if w is not None and len(w) != 7:
            raise ValueError("weekly_profile must have 7 values (Monday first)")
        if d is not None and len(d) != 24:
            raise ValueError("daily_profile must have 24 values")
        self._w, self._d = w, d
        self.max_mult = (max(w) if w else 1.0) * (max(d) if d else 1.0)

    def rate_multiplier(self, t_h: float) -> float:
        """Product of weekly and daily profile multipliers at time t (t=0 is Monday 00:00 + start_weekday)."""
        m = 1.0
        if self._w is not None:
            day = int(((t_h / 24.0) + self.start_weekday) % 7)
            m *= self._w[day]
        if self._d is not None:
            hour = int(t_h % 24)
            m *= self._d[hour]
        return m

    def times(self, rng: np.random.Generator, horizon_h: float) -> Iterator[float]:
        """Yield arrival times < horizon via Lewis-Shedler thinning.

        Thinning: candidates from rate*max_mult, accept w.p. mult(t)/max_mult. Must consume rng
        identically regardless of acceptance of downstream attributes (CRN, A-21).

        A ``Constant`` interarrival distribution is a deterministic renewal process: arrivals at
        0, gap, 2*gap, ... consuming no randomness (degenerate/verification configs rely on this).
        """
        from port_twin.distributions.parametric import Constant

        if isinstance(self.interarrival, Constant):
            gap = self.interarrival.value * self.max_mult
            t = 0.0
            while t < horizon_h:
                yield t
                if gap <= 0:
                    return
                t += gap
            return
        mean_gap = self.interarrival.mean()
        # Candidate process uses the thinned rate: rate / max_mult, i.e. gaps scaled by max_mult.
        t = rng.exponential(mean_gap * self.max_mult)
        while t < horizon_h:
            u = rng.random()  # ALWAYS consume: acceptance must not shift downstream draws (CRN)
            if u * self.max_mult <= self.rate_multiplier(t):
                yield t
            t += rng.exponential(mean_gap * self.max_mult)
