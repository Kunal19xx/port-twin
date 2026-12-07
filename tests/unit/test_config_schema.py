"""Phase 1: bad configs fail before the run; every shipped config/scenario is schema-valid."""
import pytest
import yaml
from pydantic import ValidationError

from port_twin.config.schema import ScenarioCfg, SimConfig


def test_baseline_valid(baseline_cfg):
    assert len(baseline_cfg.topology.berths) == 4 and baseline_cfg.run.horizon_h > baseline_cfg.run.warmup_h


def test_unknown_key_rejected(baseline_dict):
    d = dict(baseline_dict, typo_section={})
    with pytest.raises(ValidationError):
        SimConfig.model_validate(d)


def test_bad_distribution_name_rejected(baseline_dict):
    d = yaml.safe_load(yaml.safe_dump(baseline_dict))
    d["service"]["gate_service_min"] = {"dist": "banana"}
    with pytest.raises(ValidationError):
        SimConfig.model_validate(d)


def test_all_scenarios_schema_valid(scenario_files):
    assert scenario_files
    for f in scenario_files:
        ScenarioCfg.model_validate(yaml.safe_load(open(f)))


def test_semantic_validation_flags_bad_shares(baseline_cfg):
    from port_twin.config.validation import validate_semantics
    baseline_cfg.demand.vessel_classes["feeder"].share = 0.9  # shares now sum > 1
    assert any(i.severity == "error" and "share" in i.message for i in validate_semantics(baseline_cfg))
