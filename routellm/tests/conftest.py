"""Shared test setup.

Isolates every test from the developer's own machine configuration.
Without this, `load_config` walks the real discovery chain and merges
`$XDG_CONFIG_HOME/routellm/config.yaml` over whatever a test wrote,
so a test that passes an explicit `--config` still sees the endpoints
and tiers of whoever is running it. That is a real merge — the chain
is working as designed — but it makes results depend on the machine,
which is exactly what a test must not do.

Tests that want to exercise discovery itself set these variables
themselves (see `test_config_discovery.py` and `test_config_cli.py`);
`monkeypatch.setenv` inside a test overrides the autouse fixture, so
those keep working unchanged.
"""

import contextlib
import os
import shutil
import stat
from pathlib import Path

import pytest

import routellm.config as cfg
from routellm.tests import optional

try:
    import resource
except ImportError:  # not on Windows
    resource = None

NOFILE_CAP = 8192


def nofile_soft_target(soft: int, hard: int, infinity: int) -> int | None:
    """Soft open-file limit to request, or None to leave it as it is.

    Aims for `NOFILE_CAP`, never above the hard limit. `infinity` is the
    platform's `RLIM_INFINITY`; Linux reports it as -1, so any negative
    value counts as unlimited too.
    """

    def unlimited(value: int) -> bool:
        return value == infinity or value < 0

    if unlimited(soft):
        return None
    target = NOFILE_CAP if unlimited(hard) else min(hard, NOFILE_CAP)
    return target if soft < target else None


def pytest_configure(config):
    """Check `ROUTELLM_REQUIRE` names known groups; raise the soft open-file limit for this process and its children.

    Multi-file server runs exhaust 256 descriptors (the macOS default in
    ssh sessions) and fail with spurious connection errors. Subprocess
    servers inherit the raised limit. Best effort: a refusal is ignored.
    """
    optional.requested()
    if resource is None:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = nofile_soft_target(soft, hard, resource.RLIM_INFINITY)
        if target is not None:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        pass


#: Markers that name an optional group directly; `needs(<group>)` names any.
GROUP_MARKERS = ("pairing", "redact")


def _groups(item) -> list[str]:
    named = [m.args[0] for m in item.iter_markers("needs")]
    named += [g for g in GROUP_MARKERS if item.get_closest_marker(g)]
    return list(dict.fromkeys(named))


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Skip a test whose optional group is absent; fail it when the group is required.

    A test that needs an optional extra must skip, naming what to install,
    rather than fail with a bare `ModuleNotFoundError`; under
    `ROUTELLM_REQUIRE` (see `optional.py`) a listed group must run.
    """
    for group in _groups(item):
        optional.check(group)


def _make_writable(path: Path) -> None:
    try:
        mode = os.lstat(path).st_mode
    except OSError:
        return
    if stat.S_ISLNK(mode):
        return
    needed = 0o700 if stat.S_ISDIR(mode) else 0o600
    if (mode & needed) != needed:
        with contextlib.suppress(OSError):
            os.chmod(path, mode | needed)


def _remove_entry(entry: os.DirEntry[str]) -> None:
    path = Path(entry.path)
    if entry.is_dir(follow_symlinks=False):
        _make_writable(path)
        for root, dirs, files in os.walk(path):
            root_path = Path(root)
            for name in dirs:
                _make_writable(root_path / name)
            for name in files:
                _make_writable(root_path / name)
        shutil.rmtree(path)
    else:
        _make_writable(path)
        path.unlink(missing_ok=True)


def _reset_ambient_dir(directory: Path) -> None:
    try:
        mode = os.lstat(directory).st_mode
    except FileNotFoundError:
        directory.mkdir(parents=True, exist_ok=True)
        return
    if not stat.S_ISDIR(mode):
        directory.unlink()
        directory.mkdir(parents=True, exist_ok=True)
        return
    if (mode & 0o700) != 0o700:
        os.chmod(directory, mode | 0o700)
    with os.scandir(directory) as entries:
        for entry in entries:
            _remove_entry(entry)


@pytest.fixture(scope="session")
def _ambient_dirs(tmp_path_factory):
    """Session-scoped empty directories for ambient config isolation."""
    base = tmp_path_factory.mktemp("ambient")
    home = base / "home"
    xdg = base / "xdgconf"
    system = base / "etc" / "routellm" / "config.yaml"
    for directory in (home, xdg, system.parent):
        directory.mkdir(parents=True, exist_ok=True)
    return home, xdg, system


@pytest.fixture(autouse=True)
def _isolate_ambient_config(_ambient_dirs, monkeypatch):
    """Point HOME, XDG_CONFIG_HOME and SYSTEM_PATH at empty temp dirs.

    Autouse, so a test never reads the developer's real config by
    accident. `ROUTELLM_CONFIG` is cleared for the same reason.
    """
    home, xdg, system = _ambient_dirs

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv("ROUTELLM_CONFIG", raising=False)
    monkeypatch.setattr(cfg, "SYSTEM_PATH", str(system), raising=False)

    # Subprocesses inherit HOME and XDG_CONFIG_HOME, which covers the
    # user and project layers. SYSTEM_PATH is a module constant, so
    # the monkeypatch above reaches in-process callers only; a
    # subprocess still stats the real /etc path, which is absent on
    # every machine this runs on and is skipped as a missing layer.
    try:
        yield
    finally:
        for directory in (home, xdg, system.parent):
            _reset_ambient_dir(directory)


@pytest.fixture
def xrr_upstream(request, tmp_path_factory):
    """`xrr http serve` replaying this test's cassettes; `.url` is its base URL.

    Point an endpoint's `api_base` at `.url` (in process or in a subprocess
    server). See `xrr_upstream.py` for modes, the binary and the skip rule.
    """
    from routellm.tests import xrr_upstream as xu

    proxy = xu.start(request, tmp_path_factory.mktemp("xrr"))
    yield proxy
    proxy.close()
