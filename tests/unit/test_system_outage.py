"""System-outage wiring (A-18). Regression for the cyber_outage no-op bug: 'system:<id>' resolved to
an inert placeholder nobody consumes, and an outage with no explicit factor degraded by 1.0, so the
scenario changed nothing. Now: the selector expands to the system's ``serves`` and a missing factor
defaults to the system's ``fallback_factor``, applied as a rate (productivity) reduction - capacity
semantics on single-server resources (QC/ITV) would floor to 0 = closure, not 'manual fallback'."""
from types import SimpleNamespace

import pytest
import simpy
import yaml

from port_twin.config.overlay import apply_overrides
from port_twin.config.schema import SimConfig
from port_twin.disruptions.engine import DisruptionEngine
from port_twin.resources.registry import ResourceRegistry
from port_twin.resources.stateful import StatefulResource

_SERVED_IDS = {"ITV1", "ITV2", "gate_in", "QC1", "QC2", "RS1"}
CYBER = {"name": "tos_cyberattack", "type": "system_outage", "start_h": 100, "duration": 24,
         "affects": ["system:tos"], "recovery_ramp_h": 8}


def _registry() -> ResourceRegistry:
    """Stub registry: 2 ITVs, 1 gate resource, 2 QCs, 1 reach stacker + the system placeholder."""
    env = simpy.Environment()
    reg = ResourceRegistry()
    for rid, kind, tags in [("ITV1", "itv", ["itv"]), ("ITV2", "itv", ["itv"]),
                            ("gate_in", "gate_in", ["gate", "gate_in"]),
                            ("QC1", "qc", ["qc", "berths"]), ("QC2", "qc", ["qc", "berths"]),
                            ("RS1", "rs", ["rs", "rail"])]:
        reg.register(StatefulResource(env, rid, kind, 1, tags, ctx=None))
    reg.register(StatefulResource(env, "system:tos", "system", 1, ["system", "system:tos"], ctx=None))
    reg.register_system("tos", ["itv:*", "gate", "qc:*", "rs:RS1"])
    return reg


def _engine(baseline_dict, event: dict) -> DisruptionEngine:
    cfg = SimConfig.model_validate(apply_overrides(baseline_dict, {"events.append": event}))
    return DisruptionEngine(SimpleNamespace(cfg=cfg, registry=_registry()))


def _action(eng: DisruptionEngine, name: str = "tos_cyberattack"):
    plan = next(p for p in eng.plans if p[0].name == name)
    return plan[1][0], plan[2][0]


def test_system_selector_expands_to_served_resources():
    """'system:<id>' must constrain real equipment (union with other selectors keeps working)."""
    reg = _registry()
    assert {r.resource_id for r in reg.resolve("system:tos")} == _SERVED_IDS
    assert {r.resource_id for r in reg.resolve("system:tos|ITV1")} == _SERVED_IDS  # dedup in union


def test_unregistered_system_still_resolves_to_placeholder():
    """Backward compat: 'system:<id>' with no registered ``serves`` mapping falls through to the
    placeholder resource, so the selector still resolves (never a silent empty match)."""
    env = simpy.Environment()
    reg = ResourceRegistry()
    reg.register(StatefulResource(env, "system:tos", "system", 1, ["system", "system:tos"], ctx=None))
    assert [r.resource_id for r in reg.resolve("system:tos")] == ["system:tos"]


def test_system_serving_a_system_raises_on_cycle():
    reg = _registry()
    reg.register_system("a", ["system:b"])
    reg.register_system("b", ["system:a"])
    with pytest.raises(ValueError, match="cycle"):
        reg.resolve("system:a")


def test_outage_without_factor_degrades_to_fallback_rate(baseline_dict):
    """No capacity/productivity factor on the event => the system's fallback_factor, as a rate."""
    action, targets = _action(_engine(baseline_dict, CYBER))
    assert action.action == "slow_down"
    assert action.capacity_factor is None
    assert action.productivity_factor == pytest.approx(0.3)  # baseline.yaml: tos fallback_factor
    assert {t.resource_id for t in targets} == _SERVED_IDS


def test_explicit_productivity_factor_wins_over_fallback(baseline_dict):
    action, _ = _action(_engine(baseline_dict, {**CYBER, "productivity_factor": 0.5}))
    assert action.productivity_factor == pytest.approx(0.5)


def test_explicit_actions_are_left_untouched(baseline_dict):
    """An event with explicit actions is the author's domain - the fallback never rewrites them."""
    event = {**CYBER, "actions": [{"action": "degrade", "target": "system:tos", "capacity_factor": 0.5}]}
    action, _ = _action(_engine(baseline_dict, event))
    assert action.action == "degrade" and action.capacity_factor == pytest.approx(0.5)


def test_capacity_factor_on_template_system_outage_raises(baseline_dict):
    """Capacity is the wrong primitive for a system outage (heterogeneous served set) - fail fast,
    never silently drop it or floor the QCs/ITVs to zero."""
    with pytest.raises(ValueError, match="rate"):
        _engine(baseline_dict, {**CYBER, "capacity_factor": 0.5})


@pytest.mark.slow
def test_cyber_outage_slows_the_port_without_closing_it(baseline_cfg):
    """End-to-end regression: served equipment degrades to the fallback rate, the port keeps
    working (reduced rate, not closure), and the replication differs from baseline (not a no-op)."""
    from port_twin.experiments.runner import run_once
    overrides = yaml.safe_load(open("configs/scenarios/cyber_outage.yaml"))["overrides"]
    scn = SimConfig.model_validate(apply_overrides(baseline_cfg.model_dump(), overrides))
    base, out = run_once(baseline_cfg, 0), run_once(scn, 0)

    rs = out.events[(out.events.event_type == "resource_state")
                    & out.events.kind.isin(["qc", "itv", "gate_in", "gate_out", "rs"])]
    t0 = rs[rs.t == 100.0]  # outage applied: every touched resource degrades to the fallback rate
    assert not t0.empty and (t0.productivity < 1.0).all()
    assert t0.productivity.max() == pytest.approx(0.3)
    assert (t0.capacity >= 1).all()  # servers stay up; capacity semantics would floor single units to 0

    window = rs[(rs.t > 100.0) & (rs.t < 124.0)]
    assert (window.state == "degraded").any()  # state machine reflects the outage

    moves = out.events[(out.events.event_type == "qc_move")
                       & (out.events.t >= 100.0) & (out.events.t < 124.0)]
    assert not moves.empty  # fallback keeps the cranes moving - this is not a closure

    # not a no-op, and a slowdown (not a closure): slower crane rate => longer vessel service.
    assert out.kpis["vessel_service_mean_h"] > base.kpis["vessel_service_mean_h"]