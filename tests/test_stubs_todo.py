"""Placeholder tests for LLM to fill in. Each skips until its module is implemented.

Everything else formerly listed here now has a real test elsewhere in the suite:
- berth exclusivity / vessel time order / container conservation / utilization bounds /
  cost components: tests/invariants/test_invariants.py
- same-seed determinism, common random numbers, regression snapshot:
  tests/regression/test_determinism_and_crn.py
- loader roundtrip: tests/unit/test_cli.py + tests/unit/test_generator.py
- yard capacity: tests/invariants/test_invariants.py::test_yard_capacity_never_exceeded
"""
import pytest

TODO = [
]


@pytest.mark.parametrize("name", TODO)
def test_todo(name):
    pytest.skip("not implemented yet: " + name)