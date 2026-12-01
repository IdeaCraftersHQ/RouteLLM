"""`ROUTELLM_REQUIRE`: an absent optional group skips, a required one fails.

The helpers are exercised directly, and once end to end: a pytest run in
a subprocess, with this suite's setup hook and a group whose probe is
forced absent, reports a skip without the variable and an error with it.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from routellm.tests import optional

REPO = Path(__file__).parent.parent.parent


def outcome(call, *args):
    """The skip or fail `call` raised: a skip leaking out would hide a missed failure."""
    try:
        call(*args)
    except (pytest.skip.Exception, pytest.fail.Exception) as exc:
        return exc
    raise AssertionError(f"{call.__name__} neither skipped nor failed")


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(optional.ENV, raising=False)
    monkeypatch.delenv(optional.ENV_XRR, raising=False)
    return monkeypatch


def test_an_unrequired_absent_group_skips_naming_what_to_install(env):
    got = outcome(optional.absent, "metrics", "needs prometheus_client")
    assert isinstance(got, pytest.skip.Exception)
    assert "pip install -e '.[metrics]'" in str(got)


def test_a_required_absent_group_fails_naming_what_to_install(env):
    env.setenv(optional.ENV, "pairing, metrics")
    got = outcome(optional.absent, "metrics", "needs prometheus_client")
    assert isinstance(got, pytest.fail.Exception)
    message = str(got)
    assert "pip install -e '.[metrics]'" in message and optional.ENV in message


def test_requiring_another_group_still_skips_this_one(env):
    env.setenv(optional.ENV, "pairing")
    got = outcome(optional.absent, "metrics", "needs prometheus_client")
    assert isinstance(got, pytest.skip.Exception)


def test_importorskip_returns_the_module_when_present(env):
    env.setenv(optional.ENV, "metrics")
    assert optional.importorskip("json", "metrics").__name__ == "json"


def test_importorskip_fails_for_a_required_group(env):
    env.setenv(optional.ENV, "adapters")
    got = outcome(optional.importorskip, "no_such_module_here", "adapters")
    assert isinstance(got, pytest.fail.Exception) and "adapter-sdks" in str(got)


def test_the_xrr_alias_requires_the_xrr_group(env):
    env.setenv(optional.ENV_XRR, "1")
    assert "xrr" in optional.requested()
    got = outcome(optional.absent, "xrr", "xrr not found")
    assert isinstance(got, pytest.fail.Exception) and optional.ENV_XRR in str(got)


def test_an_unknown_group_name_is_a_usage_error(env):
    env.setenv(optional.ENV, "metrics,metrix")
    with pytest.raises(pytest.UsageError, match="metrix"):
        optional.requested()


def test_every_probed_group_has_an_install_hint():
    assert set(optional.PROBES) <= set(optional.GROUPS)


CONFTEST = """
from routellm.tests import optional
from routellm.tests.conftest import pytest_runtest_setup  # noqa: F401

optional.PROBES["metrics"] = lambda: False


def pytest_configure(config):
    config.addinivalue_line("markers", "needs(group): optional group")
"""

TEST = """
import pytest


@pytest.mark.needs("metrics")
def test_needs_metrics():
    pass
"""


def _run(tmp_path, required):
    (tmp_path / "conftest.py").write_text(textwrap.dedent(CONFTEST))
    (tmp_path / "test_probe.py").write_text(textwrap.dedent(TEST))
    env = {k: v for k, v in os.environ.items() if k not in (optional.ENV, optional.ENV_XRR)}
    env["PYTHONPATH"] = str(REPO)
    if required:
        env[optional.ENV] = required
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", str(tmp_path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )


@pytest.mark.slow
def test_a_marked_test_skips_when_its_group_is_not_required(tmp_path):
    run = _run(tmp_path, None)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 skipped" in run.stdout


@pytest.mark.slow
def test_a_marked_test_fails_when_its_group_is_required(tmp_path):
    run = _run(tmp_path, "metrics")
    assert run.returncode != 0
    assert "1 error" in run.stdout and "pip install -e '.[metrics]'" in run.stdout
