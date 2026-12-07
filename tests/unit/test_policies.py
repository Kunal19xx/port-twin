"""Policy swap by config; unknown names rejected."""
import pytest

from port_twin.policies.registry import build_policies, known_policy_names


def test_unknown_policy_name(baseline_cfg):
    baseline_cfg.policies.berth_allocation.name = "does_not_exist"
    with pytest.raises(ValueError):
        build_policies(baseline_cfg.policies)


def test_baseline_policies_registered(baseline_cfg):
    assert "fcfs" in known_policy_names()["berth_allocation"]
    assert build_policies(baseline_cfg.policies).berth is not None
