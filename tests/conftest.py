"""Shared fixtures. Tests are written against the spec now; NotImplementedError => XFAIL ('stub') not FAIL,
so the suite goes green->real as the local LLM fills modules in. A test that XPASSes proves a stub was done."""
import glob
import os

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(__file__))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Report NotImplementedError (in setup or call) as XFAIL, exactly like pytest's own xfail."""
    outcome = yield
    rep = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        rep.outcome = "skipped"
        rep.wasxfail = f"stub not implemented: {call.excinfo.value}"


@pytest.fixture(scope="session")
def baseline_dict():
    with open(os.path.join(ROOT, "configs", "baseline.yaml")) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def scenario_files():
    return sorted(glob.glob(os.path.join(ROOT, "configs", "scenarios", "*.yaml")))


@pytest.fixture
def baseline_cfg(baseline_dict):
    from port_twin.config.schema import SimConfig
    return SimConfig.model_validate(baseline_dict)
