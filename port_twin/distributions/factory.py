"""Build Distribution objects from config Quantities.

Gist §3.2: any value may be a constant or a distribution.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import numpy as np
from pydantic import BaseModel

from port_twin.config.schema import DistSpec, Quantity, SimConfig
from port_twin.distributions import parametric  # noqa: F401 - registers all families
from port_twin.distributions.base import DISTRIBUTION_REGISTRY, Distribution
from port_twin.distributions.empirical import Empirical


def build_distribution(q: Quantity, base_dir: str = ".") -> Distribution:
    """Float -> Constant; DistSpec -> registered family.

    Validate required params per family with a precise error (``dist=lognormal requires mean and cv``).
    ``cv`` may be replaced by ``sd``. Raise ValueError for unknown family / invalid parameters.
    """
    if isinstance(q, (int, float)):
        from port_twin.distributions.parametric import Constant

        return Constant(float(q))
    if not isinstance(q, DistSpec):
        raise ValueError(f"Quantity must be float or DistSpec (got {type(q)})")
    return _from_spec(q, base_dir)


def _ctor(name: str) -> Callable[..., Distribution]:
    """Registry lookup typed as a constructor (registry values are classes with extra kwargs)."""
    return cast("Callable[..., Distribution]", DISTRIBUTION_REGISTRY[name])


def _from_spec(spec: DistSpec, base_dir: str) -> Distribution:
    dist = spec.dist
    if dist not in DISTRIBUTION_REGISTRY:
        raise ValueError(f"unknown distribution family '{dist}'")
    if dist == "empirical":
        if not spec.file:
            raise ValueError("empirical requires 'file'")
        path = spec.file
        if base_dir and not path.startswith("/"):
            import os

            if not os.path.exists(path):
                path = os.path.join(base_dir, path)
        return Empirical(path, column=spec.column)
    if dist == "constant":
        _require(spec, ["value"], dist)
        return _ctor(dist)(value=spec.value)
    if dist == "uniform":
        _require(spec, ["min", "max"], dist)
        return _ctor(dist)(min=spec.min, max=spec.max)
    if dist == "triangular":
        _require(spec, ["min", "mode", "max"], dist)
        return _ctor(dist)(min=spec.min, mode=spec.mode, max=spec.max)
    if dist == "normal":
        _require(spec, ["mean", ("sd", "cv")], dist)
        sd = spec.sd if spec.sd is not None else _cv_to_sd(spec, dist)
        return _ctor(dist)(mean=spec.mean, sd=sd,
                           min=spec.min or 0.0,
                           max=spec.max if spec.max is not None else float("inf"))
    if dist == "lognormal":
        _require(spec, ["mean", ("sd", "cv")], dist)
        if spec.cv is None:
            if spec.sd is None:
                raise ValueError("lognormal requires mean and cv (or sd)")
            raise ValueError("lognormal requires mean and cv")
        return _ctor(dist)(mean=spec.mean, cv=spec.cv)
    if dist == "gamma":
        _require(spec, [("shape", "mean"), ("scale", "cv")], dist)
        if spec.shape is not None and spec.scale is not None:
            return _ctor(dist)(shape=spec.shape, scale=spec.scale)
        if spec.mean is not None and spec.cv is not None:
            shape = 1.0 / spec.cv ** 2
            scale = spec.mean * spec.cv ** 2
            return _ctor(dist)(shape=shape, scale=scale)
        raise ValueError("gamma requires (shape and scale) or (mean and cv)")
    if dist == "weibull":
        _require(spec, [("shape", "mean"), ("scale", "cv")], dist)
        if spec.shape is not None and spec.scale is not None:
            return _ctor(dist)(shape=spec.shape, scale=spec.scale)
        if spec.mean is not None and spec.cv is not None:
            shape, scale = _weibull_from_mean_cv(spec.mean, spec.cv)
            return _ctor(dist)(shape=shape, scale=scale)
        raise ValueError("weibull requires (shape and scale) or (mean and cv)")
    if dist == "exponential":
        _require(spec, ["mean"], dist)
        return _ctor(dist)(mean=spec.mean)
    raise ValueError(f"unhandled distribution '{dist}'")  # pragma: no cover


def _require(spec: DistSpec, params: list, dist: str) -> None:  # type: ignore[type-arg]
    """Each entry: a field name, or a tuple of alternative field names (at least one group needed).

    Raise ValueError listing every missing group.
    """
    missing = []
    for p in params:
        if isinstance(p, str):
            if getattr(spec, p) is None:
                missing.append(p)
        else:
            if all(getattr(spec, alt) is None for alt in p):
                missing.append("/".join(p))
    if missing:
        raise ValueError(f"dist={dist} requires {', '.join(missing)}")


def _cv_to_sd(spec: DistSpec, dist: str) -> float:
    """SD = mean * cv; error if either is missing."""
    if spec.cv is None:
        raise ValueError(f"dist={dist} requires sd or cv")
    if spec.mean is None:
        raise ValueError(f"dist={dist} requires mean")
    return spec.mean * spec.cv


def _weibull_from_mean_cv(mean: float, cv: float) -> tuple[float, float]:
    """Solve shape k and scale lambda from mean and cv numerically (bisection on k)."""
    from scipy.special import gamma as _gamma

    def cv_of_k(k: float) -> float:
        return float(np.sqrt(_gamma(1 + 2 / k) / _gamma(1 + 1 / k) ** 2 - 1.0))

    lo, hi = 0.1, 20.0
    if cv_of_k(hi) > cv:
        raise ValueError(f"weibull cv={cv} not attainable (shape <= {hi})")
    for _ in range(80):
        mid = (lo + hi) / 2
        if cv_of_k(mid) > cv:
            lo = mid
        else:
            hi = mid
    k = (lo + hi) / 2
    lam = mean / _gamma(1 + 1 / k)
    return k, float(lam)


def build_all(cfg: SimConfig) -> dict[str, Distribution]:
    """Walk a SimConfig and return {dotted_path: Distribution} for every Quantity.

    Built once per run, reused by all processes. Used by validation to fail fast.
    """
    out: dict[str, Distribution] = {}

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, DistSpec):
            out[path] = build_distribution(obj)
        elif isinstance(obj, BaseModel):
            for name, value in obj:
                walk(value, f"{path}.{name}" if path else name)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    for name, section in cfg:
        walk(section, name)
    return out


def is_nonhomogeneous(spec: DistSpec) -> bool:
    """True if spec carries a ``nonhomogeneous`` profile."""
    return spec.nonhomogeneous is not None
