"""Parametric families (all registered). Parameterisation by (mean, cv) wherever natural. Gist §3.2."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from scipy.special import ndtri

from port_twin.distributions.base import Distribution, register_distribution


@register_distribution("constant")
class Constant(Distribution):
    """Degenerate at ``value``."""

    def __init__(self, value: float) -> None:
        """Store the constant."""
        self.value = float(value)

    def sample(self, rng: np.random.Generator) -> float:
        """Return value (consumes NO randomness - keeps streams aligned)."""
        return self.value

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """N copies of value."""
        return np.full(n, self.value)

    def mean(self) -> float:
        """Value."""
        return self.value

    def cv(self) -> float:
        """0."""
        return 0.0

    def to_spec(self) -> dict[str, Any]:
        """{'dist':'constant','value':v}."""
        return {"dist": "constant", "value": self.value}


@register_distribution("uniform")
class Uniform(Distribution):
    """U(min,max). Validate min<max."""

    def __init__(self, min: float, max: float) -> None:
        """Validate min < max; store bounds."""
        if not min < max:
            raise ValueError(f"uniform requires min < max (got min={min}, max={max})")
        self.min, self.max = float(min), float(max)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        return float(rng.uniform(self.min, self.max))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        return rng.uniform(self.min, self.max, n)

    def mean(self) -> float:
        """(a+b)/2."""
        return (self.min + self.max) / 2.0

    def cv(self) -> float:
        """sd/mean."""
        return (self.max - self.min) / (self.max + self.min)

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "uniform", "min": self.min, "max": self.max}


@register_distribution("triangular")
class Triangular(Distribution):
    """Triangular(min,mode,max); require min<=mode<=max."""

    def __init__(self, min: float, mode: float, max: float) -> None:
        """Validate min <= mode <= max; store bounds."""
        if not (min <= mode <= max):
            raise ValueError(f"triangular requires min <= mode <= max (got {min}, {mode}, {max})")
        self.min, self.mode, self.max = float(min), float(mode), float(max)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        return float(rng.triangular(self.min, self.mode, self.max))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        return np.asarray(rng.triangular(self.min, self.mode, self.max, n))

    def mean(self) -> float:
        """(a+b+c)/3."""
        return (self.min + self.mode + self.max) / 3.0

    def cv(self) -> float:
        """sd/mean."""
        a, b, c = self.min, self.mode, self.max
        var = (a * a + b * b + c * c - a * b - a * c - b * c) / 18.0
        return float(np.sqrt(var) / self.mean())

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "triangular", "min": self.min, "mode": self.mode, "max": self.max}


@register_distribution("normal")
class TruncatedNormal(Distribution):
    """Normal(mean,sd) truncated to [min,max] by inverse-CDF (scipy.stats.truncnorm), default min=0.

    ``mean()`` returns the TRUNCATED mean (not the nominal).
    """

    def __init__(self, mean: float, sd: float, min: float = 0.0, max: float = float("inf")) -> None:
        """Build the truncated-normal scipy distribution."""
        if sd <= 0:
            raise ValueError(f"normal requires sd > 0 (got {sd})")
        self.nominal_mean, self.sd = float(mean), float(sd)
        self.min, self.max = float(min), float(max)
        self._a = (self.min - self.nominal_mean) / self.sd
        self._b = (self.max - self.nominal_mean) / self.sd
        self._t = stats.truncnorm(self._a, self._b, loc=self.nominal_mean, scale=self.sd)
        # Inverse-CDF constants: scipy's frozen-distribution ``rvs`` re-derives the truncation
        # log-mass (logsumexp) on EVERY scalar draw (~70us/call); caching Phi(a)/Phi(b) and using
        # ``ndtri`` directly is ~100x faster and consumes the SAME uniform stream (one draw per
        # sample, matching scipy's ``random_state.uniform``), so CRN streams stay aligned.
        from scipy.special import ndtr

        self._cdf_a = float(ndtr(self._a))
        self._cdf_b = 1.0 if self._b == float("inf") else float(ndtr(self._b))

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        u = rng.random()
        return float(self.nominal_mean
                     + self.sd * ndtri(self._cdf_a + u * (self._cdf_b - self._cdf_a)))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        u = rng.random(n)
        return self.nominal_mean + self.sd * ndtri(self._cdf_a + u * (self._cdf_b - self._cdf_a))

    def mean(self) -> float:
        """Truncated mean."""
        return float(self._t.mean())

    def cv(self) -> float:
        """Truncated sd/mean."""
        return float(self._t.std() / self._t.mean())

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "normal", "mean": self.nominal_mean, "sd": self.sd,
                "min": self.min, "max": None if self.max == float("inf") else self.max}


@register_distribution("lognormal")
class LogNormal(Distribution):
    """Lognormal from (mean, cv): sigma^2=ln(1+cv^2), mu=ln(mean)-sigma^2/2."""

    def __init__(self, mean: float, cv: float) -> None:
        """Solve mu/sigma from mean and cv."""
        if mean <= 0 or cv < 0:
            raise ValueError(f"lognormal requires mean > 0 and cv >= 0 (got mean={mean}, cv={cv})")
        self.mean_value, self.cv_value = float(mean), float(cv)
        sigma2 = np.log(1.0 + cv ** 2)
        self.sigma = float(np.sqrt(sigma2))
        self.mu = float(np.log(mean) - sigma2 / 2.0)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        return float(rng.lognormal(self.mu, self.sigma))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        return rng.lognormal(self.mu, self.sigma, n)

    def mean(self) -> float:
        """Given mean."""
        return self.mean_value

    def cv(self) -> float:
        """Given cv."""
        return self.cv_value

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "lognormal", "mean": self.mean_value, "cv": self.cv_value}


@register_distribution("gamma")
class Gamma(Distribution):
    """Gamma from (shape, scale) or (mean, cv): shape=1/cv^2, scale=mean*cv^2."""

    def __init__(self, shape: float, scale: float) -> None:
        """Validate and store shape/scale."""
        if shape <= 0 or scale <= 0:
            raise ValueError(f"gamma requires shape > 0 and scale > 0 (got {shape}, {scale})")
        self.shape, self.scale = float(shape), float(scale)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        return float(rng.gamma(self.shape, self.scale))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        return rng.gamma(self.shape, self.scale, n)

    def mean(self) -> float:
        """shape*scale."""
        return self.shape * self.scale

    def cv(self) -> float:
        """1/sqrt(shape)."""
        return float(1.0 / np.sqrt(self.shape))

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "gamma", "shape": self.shape, "scale": self.scale}


@register_distribution("weibull")
class Weibull(Distribution):
    """Weibull(shape, scale) (or mean+cv solved numerically). Used for ageing failure models."""

    def __init__(self, shape: float, scale: float) -> None:
        """Validate and store shape/scale."""
        if shape <= 0 or scale <= 0:
            raise ValueError(f"weibull requires shape > 0 and scale > 0 (got {shape}, {scale})")
        self.shape, self.scale = float(shape), float(scale)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        return float(rng.weibull(self.shape) * self.scale)

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        return rng.weibull(self.shape, n) * self.scale

    def mean(self) -> float:
        """scale*Gamma(1+1/shape)."""
        from scipy.special import gamma as _gamma

        return self.scale * float(_gamma(1.0 + 1.0 / self.shape))

    def cv(self) -> float:
        """Analytic cv."""
        from scipy.special import gamma as _gamma

        var = (self.scale ** 2) * (
            _gamma(1.0 + 2.0 / self.shape) - _gamma(1.0 + 1.0 / self.shape) ** 2
        )
        return float(np.sqrt(var) / self.mean())

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "weibull", "shape": self.shape, "scale": self.scale}


@register_distribution("exponential")
class Exponential(Distribution):
    """Exponential with given mean (cv == 1)."""

    def __init__(self, mean: float) -> None:
        """Validate and store the mean."""
        if mean <= 0:
            raise ValueError(f"exponential requires mean > 0 (got {mean})")
        self.mean_value = float(mean)

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        return float(rng.exponential(self.mean_value))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        return rng.exponential(self.mean_value, n)

    def mean(self) -> float:
        """Given mean."""
        return self.mean_value

    def cv(self) -> float:
        """1."""
        return 1.0

    def to_spec(self) -> dict[str, Any]:
        """Spec dict."""
        return {"dist": "exponential", "mean": self.mean_value}