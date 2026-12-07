"""Reproducibility metadata."""
from port_twin.config.loader import config_hash


def test_hash_stable_and_sensitive(baseline_cfg):
    h = config_hash(baseline_cfg)
    assert h == config_hash(baseline_cfg.model_copy(deep=True))
    c2 = baseline_cfg.model_copy(deep=True); c2.topology.itv_count += 1
    assert config_hash(c2) != h
    c3 = baseline_cfg.model_copy(deep=True); c3.run.seed = 999
    assert config_hash(c3) == h  # seed/replications excluded: hash identifies the MODEL


def test_manifest_has_required_fields(baseline_cfg):
    from port_twin.experiments.manifest import build_manifest
    m = build_manifest(baseline_cfg, "baseline", 0)
    assert m.config_hash and m.package_versions.get("simpy") and m.python_version
