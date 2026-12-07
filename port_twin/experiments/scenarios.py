"""Scenario expansion: single, sweep, compound. Gist §3.3."""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from port_twin.config.schema import ScenarioCfg, SimConfig


@dataclass
class ResolvedScenario:
    """A concrete runnable scenario: name, merged SimConfig, overrides applied, assumptions, overlay warnings."""

    name: str
    cfg: SimConfig
    overrides: dict
    assumptions: list
    warnings: list


def _resolve(base: SimConfig, overrides: dict) -> tuple[SimConfig, list]:
    """Apply overrides to the base dict form and re-validate; returns (cfg, warnings)."""
    from port_twin.config.overlay import apply_overrides

    merged = apply_overrides(base.model_dump(), overrides)
    warnings = list(merged.pop("_overlay_warnings", []) or [])
    return SimConfig.model_validate(merged), warnings


def expand_scenario(base: SimConfig, scn: ScenarioCfg, library: dict) -> list[ResolvedScenario]:
    """single -> 1 item; compound -> overlays from ``scn.compose`` merged in order (events concatenated);
    sweep -> one item per grid point / LHS sample (name '<scn>__<k>', sample values recorded in overrides)."""
    if scn.mode == "single":
        cfg, warnings = _resolve(base, scn.overrides)
        return [ResolvedScenario(scn.name, cfg, dict(scn.overrides), list(scn.assumptions), warnings)]

    if scn.mode == "compound":
        from port_twin.config.overlay import merge_scenarios

        members: list[ScenarioCfg] = []
        for member_name in scn.compose:
            member = library.get(member_name)
            if member is None:
                raise KeyError(f"scenario '{scn.name}' composes unknown scenario '{member_name}'")
            if member.mode == "compound":
                raise ValueError(f"compound scenario '{member_name}' cannot itself be a compose member")
            members.append(member)
        merged = merge_scenarios(base.model_dump(), members)
        warnings = list(merged.pop("_overlay_warnings", []) or [])
        cfg = SimConfig.model_validate(merged)
        overrides: dict = {}
        for member in members:
            overrides.update(member.overrides)  # later members win on conflicts (matches merge order)
        assumptions = sorted(set(scn.assumptions) | {a for m in members for a in m.assumptions}
                             | set(base.assumptions))
        return [ResolvedScenario(scn.name, cfg, overrides, assumptions, warnings)]

    # sweep
    if scn.sweep is None:
        raise ValueError(f"scenario '{scn.name}' has mode=sweep but no sweep block")
    if scn.sweep.method == "grid":
        samples = grid(scn.sweep.parameters)
    else:
        n = scn.sweep.n_samples or 10
        samples = latin_hypercube(scn.sweep.parameters, n, scn.sweep.sweep_seed)
    out: list[ResolvedScenario] = []
    for k, sample in enumerate(samples):
        cfg, warnings = _resolve(base, sample)
        out.append(ResolvedScenario(f"{scn.name}__{k}", cfg, dict(sample),
                                    list(scn.assumptions) + list(base.assumptions), warnings))
    return out


def _is_int_param(spec: Any) -> bool:
    """Integer-typed parameter: both bounds given as ints (grid: all values int)."""
    if isinstance(spec, dict):
        lo, hi = spec.get("min"), spec.get("max")
        return isinstance(lo, int) and isinstance(hi, int) and not isinstance(lo, bool) \
            and not isinstance(hi, bool)
    if isinstance(spec, (list, tuple)) and len(spec):
        return all(isinstance(v, int) and not isinstance(v, bool) for v in spec)
    return False


def latin_hypercube(parameters: dict, n: int, seed: int) -> list[dict]:
    """Stratified LHS over {path: {min,max}} (scipy.stats.qmc), integers rounded for integer-typed params."""
    from scipy.stats import qmc

    paths = list(parameters)
    if not paths:
        return []
    sampler = qmc.LatinHypercube(d=len(paths), seed=int(seed))
    unit = sampler.random(n=int(n))  # (n, d) in [0, 1)
    out: list[dict] = []
    for i in range(int(n)):
        sample: dict = {}
        for j, path in enumerate(paths):
            spec = parameters[path]
            lo, hi = float(spec["min"]), float(spec["max"])
            value = lo + unit[i, j] * (hi - lo)
            if _is_int_param(spec):
                value = int(round(value))
                value = max(int(spec["min"]), min(int(spec["max"]), value))
            sample[path] = value
        out.append(sample)
    return out


def grid(parameters: dict) -> list[dict]:
    """Cartesian product of {path: [values]}."""
    paths = list(parameters)
    value_lists = [list(parameters[p]) for p in paths]
    return [dict(zip(paths, combo, strict=True)) for combo in itertools.product(*value_lists)]


def load_library(scenario_dir: str) -> dict:
    """{name: ScenarioCfg} for all YAMLs in a directory; duplicate names => error."""
    library: dict[str, ScenarioCfg] = {}
    for path in sorted(Path(scenario_dir).glob("*.yaml")):
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        scn = ScenarioCfg.model_validate(raw)
        if scn.name in library:
            raise ValueError(f"duplicate scenario name '{scn.name}' in {library[scn.name]} and {path}")
        library[scn.name] = scn
    return library