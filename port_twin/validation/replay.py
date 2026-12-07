"""Replay of a known disruption (e.g. a past storm). Gist §7."""
from __future__ import annotations


def replay_disruption(base_cfg, disruption: dict, history) -> dict:
    """Inject the historical event (start/duration/affects), run replications, compare impact KPIs
    (peak queue, recovery time, lost TEU) with observed; return pass/fail with diagnostics."""
    raise NotImplementedError("validation.replay.replay_disruption")
