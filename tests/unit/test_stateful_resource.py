"""Generic resource-state mechanism (strike == storm == breakdown)."""
import simpy

from port_twin.resources.stateful import AvailState, Constraint, StatefulResource


def _res(cap=4):
    env = simpy.Environment()
    return env, StatefulResource(env, "QC1", "qc", cap, ["qc"], ctx=None)


def test_min_capacity_product_productivity():
    _, r = _res()
    r.add_constraint(Constraint("a", "event", 0.5, 0.8))
    r.add_constraint(Constraint("b", "weather", 0.75, 0.5))
    assert r.effective_capacity == 2 and abs(r.productivity - 0.4) < 1e-12 and r.state == AvailState.DEGRADED


def test_down_and_recovery():
    _, r = _res()
    r.add_constraint(Constraint("x", "breakdown", 0.0))
    assert r.state == AvailState.DOWN
    r.remove_constraint("x")
    assert r.state == AvailState.AVAILABLE and r.effective_capacity == 4
