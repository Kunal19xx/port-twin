"""Scenario = overlay: the baseline is never mutated; operators behave as documented."""
import copy

from port_twin.config.overlay import apply_overrides, config_diff


def test_append_scale_and_no_mutation(baseline_dict):
    snap = copy.deepcopy(baseline_dict)
    out = apply_overrides(baseline_dict, {
        "topology.berths.append": {"id": "B5", "length_m": 400, "depth_m": 16, "cranes": 3},
        "demand.volume_scale.scale": 1.25})
    assert baseline_dict == snap
    assert len(out["topology"]["berths"]) == 5 and out["demand"]["volume_scale"] == 1.25


def test_keyed_list_addressing(baseline_dict):
    out = apply_overrides(baseline_dict, {"topology.berths[id=B1].cranes": 4})
    assert out["topology"]["berths"][0]["cranes"] == 4


def test_unknown_path_raises(baseline_dict):
    import pytest
    from port_twin.config.overlay import OverlayError
    with pytest.raises(OverlayError):
        apply_overrides(baseline_dict, {"topology.nonexistent.x": 1})


def test_diff_lists_only_changes(baseline_dict):
    out = apply_overrides(baseline_dict, {"run.seed": 7})
    assert config_diff(baseline_dict, out) == [("run.seed", 42, 7)]
