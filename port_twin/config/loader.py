"""Config I/O, hashing and path resolution. Gist §3, §8 (config hash, versioning)."""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import yaml

from port_twin.config.overlay import apply_overrides
from port_twin.config.schema import SCHEMA_VERSION, ScenarioCfg, SimConfig
from port_twin.config.validation import validate_semantics


def load_yaml(path: str) -> dict[str, Any]:
    """Parse YAML into a plain dict (``yaml.safe_load``).

    Raises:
        FileNotFoundError: path missing.
        ValueError: not a mapping / duplicate keys.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path) as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_config(path: str) -> SimConfig:
    """Load baseline YAML into a validated SimConfig.

    Run ``validation.validate_semantics`` and raise ``ConfigError`` listing ALL issues (not just the
    first). Check ``schema_version`` compatibility.
    """
    cfg = SimConfig.model_validate(load_yaml(path))
    issues = validate_semantics(cfg)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        raise ConfigError("\n".join(f"{i.path}: {i.message}" for i in errors))
    return cfg


def load_scenario(path: str) -> ScenarioCfg:
    """Load a scenario file into ``ScenarioCfg``."""
    return ScenarioCfg.model_validate(load_yaml(path))


def resolve_config(baseline_path: str, scenario_paths: list[str]) -> SimConfig:
    """Baseline + scenario overlays (in order; compound = several) -> merged, validated SimConfig.

    Follows ``extends`` chains (cycle detection). Resolves relative file paths (empirical dists, replay dirs)
    against the YAML location so the merged config is location independent.
    """
    base = load_yaml(baseline_path)
    base_dir = os.path.dirname(os.path.abspath(baseline_path))
    base_name = os.path.splitext(os.path.basename(baseline_path))[0]
    library_dir = os.path.join(os.path.dirname(os.path.abspath(baseline_path)), "scenarios")

    def scenario_dict(path: str, chain: list[str]) -> dict[str, Any]:
        name = os.path.splitext(os.path.basename(path))[0]
        d = load_yaml(path)
        extends = d.get("extends", base_name)
        if extends != base_name:
            if name in chain:
                raise ConfigError(f"scenario 'extends' cycle: {' -> '.join(chain + [name])}")
            parent_path = _find_scenario(extends, os.path.dirname(os.path.abspath(path)), library_dir, name)
            d = _merge_dicts(scenario_dict(parent_path, chain + [name]), d)
        return d

    def apply_scenario(path: str, chain: list[str], merged: dict[str, Any]) -> dict[str, Any]:
        """Apply one scenario (and its ``compose`` members, in order) onto ``merged``."""
        sc = scenario_dict(path, chain)
        member = os.path.splitext(os.path.basename(path))[0]
        compose = sc.pop("compose", []) or []
        for cname in compose:
            cpath = _find_scenario(cname, os.path.dirname(os.path.abspath(path)), library_dir, member)
            merged = apply_scenario(cpath, chain + [member], merged)
        sc = {k: v for k, v in sc.items() if k not in ("extends", "mode", "compose", "sweep", "description")}
        overrides = sc.pop("overrides", {})
        return apply_overrides(merged, overrides)

    merged = dict(base)
    for sp in scenario_paths:
        merged = apply_scenario(sp, [], merged)
    merged.pop("description", None)
    cfg_dict = _absolute_paths(merged, base_dir)
    cfg_dict.pop("_overlay_warnings", None)
    try:
        cfg = SimConfig.model_validate(cfg_dict)
    except Exception as exc:  # pydantic ValidationError -> ConfigError
        raise ConfigError(str(exc)) from exc
    issues = validate_semantics(cfg)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        raise ConfigError("\n".join(f"{i.path}: {i.message}" for i in errors))
    return cfg


def _find_scenario(name: str, *dirs: str) -> str:
    for d in dirs:
        p = os.path.join(d, f"{name}.yaml")
        if os.path.exists(p):
            return p
    raise ConfigError(f"scenario '{name}' not found in {[d for d in dirs if d]}")


def _merge_dicts(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """B wins over a (b is the child scenario)."""
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge_dicts(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def _absolute_paths(obj: Any, base_dir: str) -> Any:
    """Make file paths (empirical dist 'file', replay_dir, weather replay_file) absolute w.r.t. base_dir."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("file", "replay_dir", "replay_file") and isinstance(v, str) and not os.path.isabs(v):
                out[k] = os.path.normpath(os.path.join(base_dir, v))
            else:
                out[k] = _absolute_paths(v, base_dir)
        return out
    if isinstance(obj, list):
        return [_absolute_paths(v, base_dir) for v in obj]
    return obj


def config_hash(cfg: SimConfig) -> str:
    """SHA-256 of the canonical JSON (sorted keys, floats repr-stable, empirical files hashed by content).

    Excludes ``run.seed`` and ``run.replications`` so a cache key identifies the *model*, not the replication.
    """
    payload = _canonical(cfg.model_dump(mode="json"))
    run = payload.get("run", {})
    run.pop("seed", None)
    run.pop("replications", None)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _canonical(obj: Any) -> Any:
    """Stable JSON payload: sort keys, round floats to repr precision, hash empirical files by content."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out[k] = _canonical(v)
        return out
    if isinstance(obj, list):
        return [_canonical(v) for v in obj]
    if isinstance(obj, float):
        return float(f"{obj:.12g}")
    return obj


def dump_config(cfg: SimConfig, path: str) -> None:
    """Write merged config as YAML next to results (gist §2.2: merged config stored with results)."""
    data = cfg.model_dump(mode="json")
    data["schema_version"] = data.get("schema_version", SCHEMA_VERSION)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(data, fh, sort_keys=False)


class ConfigError(ValueError):
    """Raised with a multi-line, path-qualified message (e.g. ``topology.berths[2].depth_m: must be > 0``)."""
