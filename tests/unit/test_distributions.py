"""Distribution registry: uniform interface, correct moments."""
import numpy as np
import pytest

from port_twin.config.schema import DistSpec
from port_twin.distributions.factory import build_distribution

FAMILIES = [
    DistSpec(dist="constant", value=2.0), DistSpec(dist="uniform", min=1, max=3),
    DistSpec(dist="triangular", min=1, mode=2, max=6), DistSpec(dist="normal", mean=5, sd=1, min=0),
    DistSpec(dist="lognormal", mean=2.1, cv=0.25), DistSpec(dist="gamma", shape=2, scale=3),
    DistSpec(dist="weibull", shape=1.5, scale=4), DistSpec(dist="exponential", mean=9.6)]


@pytest.mark.parametrize("spec", FAMILIES, ids=lambda s: s.dist)
def test_sample_mean_matches_analytic(spec):
    d = build_distribution(spec)
    x = d.sample_n(np.random.default_rng(0), 200_000)
    assert x.min() >= 0 and abs(x.mean() - d.mean()) / d.mean() < 0.02


def test_float_is_constant_and_consumes_no_randomness():
    d, rng = build_distribution(3.0), np.random.default_rng(1)
    state = rng.bit_generator.state
    assert d.sample(rng) == 3.0 and rng.bit_generator.state == state


def test_sample_n1_equals_sample():
    d = build_distribution(DistSpec(dist="lognormal", mean=2, cv=0.3))
    assert d.sample_n(np.random.default_rng(5), 1)[0] == d.sample(np.random.default_rng(5))


def test_missing_param_error_is_specific():
    with pytest.raises(ValueError, match="lognormal"):
        build_distribution(DistSpec(dist="lognormal", mean=2))
