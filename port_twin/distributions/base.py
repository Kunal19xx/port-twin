"""Distribution interface and registry. Gist §3.2: one call interface for every random quantity."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np


class Distribution(ABC):
    """Uniform interface. Instances are immutable and hold NO rng (the caller passes the stream)."""

    @abstractmethod
    def sample(self, rng: np.random.Generator) -> float:
        """One draw (always >= 0 for durations; truncated families must truncate, not clip-and-bias)."""

    @abstractmethod
    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Vectorised draws; ``sample_n(rng,1)[0]`` must equal ``sample(rng)`` for the same rng state."""

    @abstractmethod
    def mean(self) -> float:
        """Analytic (or empirical) mean - used by utilisation pre-checks and M/M/c verification."""

    @abstractmethod
    def cv(self) -> float:
        """Coefficient of variation (sd/mean)."""

    @abstractmethod
    def to_spec(self) -> dict[str, object]:
        """Round-trip back to a ``DistSpec``-compatible dict (for manifests/reports)."""


DISTRIBUTION_REGISTRY: dict[str, type[Distribution]] = {}


def register_distribution(name: str) -> Callable[[type[Distribution]], type[Distribution]]:
    """Class decorator adding a family to ``DISTRIBUTION_REGISTRY`` (error on duplicate name)."""

    def deco(cls: type[Distribution]) -> type[Distribution]:
        if name in DISTRIBUTION_REGISTRY:
            raise ValueError(f"distribution '{name}' registered twice")
        DISTRIBUTION_REGISTRY[name] = cls
        return cls

    return deco
