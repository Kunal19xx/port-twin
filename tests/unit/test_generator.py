import numpy as np
from port_twin.config import GeneratorConfig
from port_twin.data.generator import generate_all, check_internal_consistency, write_dataset


def test_consistency():
    tables, params = generate_all(GeneratorConfig(seed=1))
    assert check_internal_consistency(tables) == []
    assert len(tables["vessels"]) > 5 and len(tables["containers"]) > 100


def test_reproducible():
    a, _ = generate_all(GeneratorConfig(seed=7))
    b, _ = generate_all(GeneratorConfig(seed=7))
    c, _ = generate_all(GeneratorConfig(seed=8))
    assert a["containers"].equals(b["containers"])
    assert not a["vessels"].equals(c["vessels"])


def test_write(tmp_path):
    t, p = generate_all(GeneratorConfig(seed=3, horizon_days=3))
    write_dataset(t, p, str(tmp_path))
    assert (tmp_path / "vessels.csv").exists() and (tmp_path / "parameters.json").exists()
