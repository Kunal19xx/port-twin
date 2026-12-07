"""Event type templates (configs/event_templates.yaml). Gist §4.4."""
from __future__ import annotations

from typing import Any

import yaml

from port_twin.config.schema import ActionCfg, EventCfg


def load_templates(path: str) -> dict:
    """Load {type: [action dict]}; placeholders {affects},{cf},{pf} are substituted in ``expand_event``."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return {str(k): list(v) for k, v in raw.items()}


def expand_event(ev: EventCfg, templates: dict) -> list[ActionCfg]:
    """Return ``ev.actions`` if given else the template actions with placeholders filled. Unknown type
    without explicit actions => ValueError."""
    if ev.actions:
        return list(ev.actions)
    if ev.type not in templates:
        msg = (f"event '{ev.name}' type '{ev.type}' has no template in configs/event_templates.yaml "
               f"and no explicit actions")
        raise ValueError(msg)
    affects = "|".join(ev.affects)
    cf = _fmt(ev.capacity_factor)
    pf = _fmt(ev.productivity_factor)
    out: list[ActionCfg] = []
    for action in templates[ev.type]:
        filled: dict[str, Any] = {}
        for key, val in action.items():
            filled[key] = _substitute(val, {"{affects}": affects, "{cf}": cf, "{pf}": pf})
        out.append(ActionCfg.model_validate(filled))
    return out


def _fmt(value: Any) -> Any:
    """Format a factor placeholder value (None stays None so the schema default applies)."""
    if value is None:
        return None
    if isinstance(value, float) and value == int(value):
        return int(value)
    return value


def _substitute(value: Any, mapping: dict) -> Any:
    """Replace '{placeholder}' tokens inside strings; whole-token placeholders keep their native type."""
    if isinstance(value, str):
        for token, repl in mapping.items():
            if value == token:
                return repl
            if token in value:
                value = value.replace(token, str(repl))
        return value
    if isinstance(value, dict):
        return {k: _substitute(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, mapping) for v in value]
    return value