"""Run manifest. Gist §2.6, §8."""
from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone

from port_twin.config.loader import config_hash
from port_twin.config.schema import SimConfig


@dataclass
class RunManifest:
    """Everything needed to reproduce a run exactly.

    Attributes: config_hash, scenario_name, seed, replication, code_commit (git rev + dirty flag),
    package_versions ({simpy,numpy,pandas,...}), python_version, platform, timestamps, wall_s,
    config_path (merged YAML saved beside results), data_hashes ({file: sha256}), schema_version.
    """

    config_hash: str
    scenario_name: str
    seed: int
    replication: int
    code_commit: str = ""
    package_versions: dict[str, str] = field(default_factory=dict)
    python_version: str = ""
    platform: str = ""
    started_utc: str = ""
    finished_utc: str = ""
    wall_s: float = 0.0
    overlay_warnings: list[str] = field(default_factory=list)
    config_path: str = ""
    data_hashes: dict[str, str] = field(default_factory=dict)
    schema_version: str = ""


_PACKAGES = ("simpy", "numpy", "pandas", "scipy", "pydantic", "pyyaml", "pyarrow")


def build_manifest(cfg: SimConfig, scenario_name: str, replication: int) -> RunManifest:
    """Collect git commit (+dirty), versions via importlib.metadata, timestamps, file hashes."""
    versions = {}
    for pkg in _PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    return RunManifest(
        config_hash=config_hash(cfg),
        scenario_name=scenario_name,
        seed=cfg.run.seed,
        replication=replication,
        code_commit=_git_commit(),
        package_versions=versions,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        schema_version=cfg.schema_version,
    )


def _git_commit() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        if rev.returncode == 0:
            return rev.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return ""


def write_manifest(m: RunManifest, path: str) -> None:
    """JSON, sorted keys."""
    import json

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(m.__dict__, fh, sort_keys=True, indent=2)
