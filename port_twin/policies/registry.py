"""Policy registry: swap by config name. Phase 5 exit: identical policy => identical results."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from port_twin.config.schema import PoliciesCfg
from port_twin.policies.base import PolicyBundle

POLICY_REGISTRY: dict[tuple[str, str], type[Any]] = {}  # {(kind, name): class}


def register_policy(kind: str, name: str) -> Callable[[type], type]:
    """Decorator registering a policy class under (kind, name); duplicate => error."""

    def decorate(cls: type) -> type:
        key = (kind, name)
        if key in POLICY_REGISTRY:
            msg = f"policy ({kind}, {name}) already registered"
            raise ValueError(msg)
        POLICY_REGISTRY[key] = cls
        return cls

    return decorate


def _instantiate(cls: type, params: dict[str, Any]) -> Any:
    """Build a policy, passing ``params`` as constructor keywords (empty params => no-arg ctor)."""
    return cls(**params) if params else cls()


def build_policies(cfg: PoliciesCfg) -> PolicyBundle:
    """Instantiate each policy with its params; unknown (kind,name) => ValueError listing valid names."""
    slots = {
        "berth_allocation": cfg.berth_allocation,
        "crane_assignment": cfg.crane_assignment,
        "yard_allocation": cfg.yard_allocation,
        "dispatching": cfg.dispatching,
        "maintenance": cfg.maintenance,
        "gate_appointment": cfg.gate_appointment,
    }
    built: dict[str, Any] = {}
    for slot, spec in slots.items():
        match = [cls for (k, n), cls in POLICY_REGISTRY.items() if k == slot and n == spec.name]
        if not match:
            valid = ", ".join(sorted(n for (k, n) in POLICY_REGISTRY if k == slot))
            msg = f"unknown {slot} policy '{spec.name}'; valid names: {valid}"
            raise ValueError(msg)
        built[slot] = _instantiate(match[0], dict(spec.params))
    return PolicyBundle(
        berth=built["berth_allocation"], crane=built["crane_assignment"],
        yard=built["yard_allocation"], dispatch=built["dispatching"],
        maintenance=built["maintenance"], gate=built["gate_appointment"])


def known_policy_names() -> dict[str, list[str]]:
    """{kind: [names]} for config validation and docs."""
    out: dict[str, list[str]] = {}
    for kind, name in sorted(POLICY_REGISTRY):
        out.setdefault(kind, []).append(name)
    return out