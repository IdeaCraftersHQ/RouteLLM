"""The `state:` section, the backend registry, the atomic check and the store's own breaker."""

import asyncio
import os
import stat
import sys
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

from routellm.config import ConfigError
from routellm.server_config import SERVER_SECTIONS, build_state_config
from routellm.state import (
    ATOMIC_HOLDERS,
    Backend,
    GuardedStore,
    MemoryStore,
    StateConfig,
    StateUnavailable,
    build_state_store,
    check_holders,
    registry,
)


class PutOnlyStore(MemoryStore):
    """A stand-in for a backend that cannot check and update in one step."""

    atomic = False


class RecordingStore(MemoryStore):
    """A stand-in backend that records every store it closes."""

    closed_stores: ClassVar[list] = []

    async def close(self):
        RecordingStore.closed_stores.append(self)
        await super().close()


class FileStore(MemoryStore):
    """A stand-in for a file-backed backend; remembers the path it was given."""

    @classmethod
    def from_config(cls, config, path):
        store = cls()
        store.path = path
        return store


# The module as pytest imported it, so the registry loads these very classes.
HERE = __name__


@pytest.fixture
def fake_backends(monkeypatch):
    for backend in (
        Backend("putonly", f"{HERE}:PutOnlyStore"),
        Backend("file", f"{HERE}:FileStore", uses_path=True),
        Backend("recording", f"{HERE}:RecordingStore"),
        Backend("missing", "routellm_no_such_module.store:Store", extra="state"),
    ):
        monkeypatch.setitem(registry.BACKENDS, backend.name, backend)


# -- the section -----------------------------------------------------------


def test_state_is_a_server_section():
    assert "state" in SERVER_SECTIONS


def test_an_absent_section_means_memory():
    config = build_state_config({})
    assert config == StateConfig()
    assert (config.backend, config.prefix, config.path) == ("memory", "routellm/", None)
    assert (config.timeout_ms, config.refresh_ms) == (50, 1000)
    assert build_state_config({"state": None}) == StateConfig()


def test_every_key_is_read():
    config = build_state_config(
        {"state": {"backend": "memory", "prefix": "gw1/", "timeout_ms": 20, "refresh_ms": 500}}
    )
    assert (config.prefix, config.timeout_ms, config.refresh_ms) == ("gw1/", 20, 500)


@pytest.mark.parametrize(
    "section, match",
    [
        ("memory", "`state:` must be a mapping"),
        ({"backend": "memory", "ttl": 3}, "ttl"),
        ({"timeout_ms": 0}, "timeout_ms"),
        ({"timeout_ms": -5}, "timeout_ms"),
        ({"refresh_ms": 0}, "refresh_ms"),
        ({"backend": ""}, "backend"),
        ({"backend": 3}, "backend"),
        ({"prefix": 3}, "prefix"),
        ({"path": "state.db"}, "path.*memory"),
        ({"backend": "nosuch"}, "unknown state backend `nosuch`.*memory"),
    ],
)
def test_section_errors(section, match):
    with pytest.raises(ConfigError, match=match):
        build_state_config({"state": section})


def test_errors_name_the_section():
    with pytest.raises(ConfigError, match="invalid `state:` section"):
        build_state_config({"state": {"refresh_ms": 0}})


def test_a_file_backend_needs_a_path(fake_backends):
    with pytest.raises(ConfigError, match=r"state.path"):
        build_state_config({"state": {"backend": "file"}})


def test_a_backend_that_is_not_installed_names_its_extra(fake_backends):
    config = build_state_config({"state": {"backend": "missing"}})
    with pytest.raises(ConfigError, match=r"pip install 'routellm\[state\]'"):
        build_state_store(config)


# -- building the store -----------------------------------------------------


def test_the_default_store_is_a_guarded_memory_store():
    store = build_state_store(StateConfig(timeout_ms=30))
    assert isinstance(store, GuardedStore)
    assert isinstance(store.inner, MemoryStore)
    assert (store.backend, store.atomic, store.prefix) == ("memory", True, "routellm/")
    assert store.timeout_s == pytest.approx(0.03)


def test_a_file_backend_gets_its_path_resolved_and_private(fake_backends, tmp_path):
    config = build_state_config({"state": {"backend": "file", "path": "data/state.db"}})
    store = build_state_store(config, str(tmp_path / "config.yaml"))
    path = tmp_path / "data" / "state.db"
    assert store.inner.path == path
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(path.parent).st_mode) == 0o700


def test_a_file_backend_refuses_a_wide_directory(fake_backends, tmp_path):
    wide = tmp_path / "wide"
    wide.mkdir(mode=0o755)
    os.chmod(wide, 0o755)
    config = build_state_config({"state": {"backend": "file", "path": str(wide / "s.db")}})
    with pytest.raises(ConfigError, match=r"state dir .* must be 0700"):
        build_state_store(config)


# -- the atomic check ---------------------------------------------------------


def test_money_and_privacy_holders_need_atomic():
    assert {"payment_budget", "comparison_budget", "quota", "sticky_floor"} <= ATOMIC_HOLDERS
    assert not {"cooldowns", "breakers", "sessions"} & ATOMIC_HOLDERS


@pytest.mark.parametrize("holder", sorted(ATOMIC_HOLDERS))
def test_a_non_atomic_backend_refuses_each_holder_that_needs_atomic(holder):
    with pytest.raises(ConfigError, match=f"putonly.*{holder}"):
        check_holders([holder, "cooldowns"], "putonly", atomic=False)


def test_a_non_atomic_backend_may_hold_quality_state():
    check_holders(["cooldowns", "breakers", "sessions"], "putonly", atomic=False)


def test_an_atomic_backend_may_hold_everything():
    check_holders([*ATOMIC_HOLDERS, "cooldowns"], "memory", atomic=True)


def test_an_unknown_holder_is_a_programming_error():
    with pytest.raises(ValueError):
        check_holders(["wallet"], "memory", atomic=True)


def test_building_a_store_runs_the_check(fake_backends):
    config = build_state_config({"state": {"backend": "putonly"}})
    with pytest.raises(ConfigError, match="payment_budget"):
        build_state_store(config, holders=["payment_budget"])
    assert build_state_store(config, holders=["sessions"]).atomic is False


# -- the store's own breaker ----------------------------------------------------


class FlakyStore(MemoryStore):
    """Fails while `failing` is set; counts the calls that reached it."""

    def __init__(self):
        super().__init__()
        self.failing = True
        self.calls = 0

    async def get(self, key):
        self.calls += 1
        if self.failing:
            raise StateUnavailable("down")
        return await super().get(key)


class SlowStore(MemoryStore):
    async def get(self, key):
        await asyncio.sleep(1)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.mark.asyncio
async def test_repeated_failures_open_the_breaker_and_skip_the_store():
    inner, clock = FlakyStore(), Clock()
    store = GuardedStore(inner, backend="flaky", failure_threshold=3, open_s=5, clock=clock)
    for _ in range(3):
        with pytest.raises(StateUnavailable):
            await store.get("a")
    assert inner.calls == 3
    with pytest.raises(StateUnavailable, match="skipped"):
        await store.get("a")
    assert inner.calls == 3


@pytest.mark.asyncio
async def test_after_the_open_window_the_store_is_tried_again():
    inner, clock = FlakyStore(), Clock()
    store = GuardedStore(inner, backend="flaky", failure_threshold=3, open_s=5, clock=clock)
    for _ in range(3):
        with pytest.raises(StateUnavailable):
            await store.get("a")
    clock.now += 5.1
    # Still failing: one trial, then skipped again at once.
    with pytest.raises(StateUnavailable, match="down"):
        await store.get("a")
    with pytest.raises(StateUnavailable, match="skipped"):
        await store.get("a")
    assert inner.calls == 4
    clock.now += 5.1
    inner.failing = False
    assert await store.get("a") is None
    assert inner.calls == 5


@pytest.mark.asyncio
async def test_a_success_resets_the_failure_count():
    inner, clock = FlakyStore(), Clock()
    store = GuardedStore(inner, backend="flaky", failure_threshold=3, open_s=5, clock=clock)
    for failing in (True, True, False, True, True):
        inner.failing = failing
        if failing:
            with pytest.raises(StateUnavailable):
                await store.get("a")
        else:
            await store.get("a")
    inner.failing = False
    await store.get("a")
    assert inner.calls == 6


@pytest.mark.asyncio
async def test_a_slow_store_times_out_as_unavailable():
    store = GuardedStore(SlowStore(), backend="slow", timeout_ms=20)
    with pytest.raises(StateUnavailable, match="timed out"):
        await store.get("a")


def test_an_unavailable_store_reports_an_unknown_outcome_unless_told_otherwise():
    assert StateUnavailable("down").unchanged is False
    assert StateUnavailable("down", unchanged=True).unchanged is True


@pytest.mark.asyncio
async def test_a_call_the_breaker_skips_changed_nothing():
    inner, clock = FlakyStore(), Clock()
    store = GuardedStore(inner, backend="flaky", failure_threshold=1, open_s=5, clock=clock)
    with pytest.raises(StateUnavailable):
        await store.get("a")
    with pytest.raises(StateUnavailable, match="skipped") as failure:
        await store.get("a")
    assert failure.value.unchanged is True


@pytest.mark.asyncio
async def test_a_timed_out_call_has_an_unknown_outcome():
    store = GuardedStore(SlowStore(), backend="slow", timeout_ms=20)
    with pytest.raises(StateUnavailable, match="timed out") as failure:
        await store.get("a")
    assert failure.value.unchanged is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "unchanged"),
    [
        (StateUnavailable("busy", unchanged=True), True),
        (StateUnavailable("lost"), False),
        (OSError("disk"), False),
    ],
)
async def test_the_guard_keeps_what_the_backend_says_about_the_outcome(error, unchanged):
    class Failing(MemoryStore):
        async def incr(self, key, delta, *, ttl_s=None, ceiling=None):
            raise error

    store = GuardedStore(Failing(), backend="failing")
    with pytest.raises(StateUnavailable) as failure:
        await store.incr("c", 1)
    assert failure.value.unchanged is unchanged


@pytest.mark.asyncio
async def test_a_programming_error_passes_through_and_does_not_count():
    inner, clock = FlakyStore(), Clock()
    inner.failing = False
    store = GuardedStore(inner, backend="flaky", failure_threshold=1, clock=clock)
    for _ in range(3):
        with pytest.raises(TypeError):
            await store.put("a", "not bytes")
    await store.put("a", b"ok")


# -- the app ------------------------------------------------------------------------


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    import routellm.openai_server as module

    return module


# The server refuses to start with nothing to route into.
ROUTABLE = (
    "endpoints:\n"
    "  big: {model: m_big}\n"
    "  small: {model: m_small}\n"
    "tiers:\n"
    "  default: {router: random, strong: big, weak: small}\n"
)


def _serve(server, tmp_path, config_text, routable=True, **settings):
    config = tmp_path / "gateway.yaml"
    config.write_text((ROUTABLE if routable else "") + config_text)
    return server.create_app(
        server.ServerSettings(config=str(config), routers=["random"], **settings)
    )


def test_the_app_opens_and_closes_the_store_with_the_section(server, tmp_path):
    app = _serve(server, tmp_path, "state:\n  backend: memory\n  prefix: gw1/\n")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        store = app.state.state_store
        assert isinstance(store, GuardedStore) and store.prefix == "gw1/"
        assert server.CONTROLLER.state_store is store
    assert store.closed
    assert app.state.state_store is None


def test_the_app_opens_a_memory_store_without_the_section(server, tmp_path):
    app = _serve(server, tmp_path, "cache:\n  enabled: false\n")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        store = app.state.state_store
        assert (store.backend, store.prefix) == ("memory", "routellm/")
    assert store.closed


def test_the_app_refuses_a_payment_budget_on_a_non_atomic_backend(server, tmp_path, fake_backends):
    app = _serve(server, tmp_path, "state:\n  backend: putonly\n", payment_budget="$1.00")
    with pytest.raises(ConfigError, match=r"putonly.*payment_budget"):
        with TestClient(app):
            pass


def test_the_app_starts_on_a_non_atomic_backend_without_money_or_privacy_state(
    server, tmp_path, fake_backends
):
    app = _serve(server, tmp_path, "state:\n  backend: putonly\n")
    with TestClient(app):
        assert app.state.state_store.atomic is False


def test_a_startup_error_after_the_store_is_built_closes_it(
    server, tmp_path, fake_backends, monkeypatch
):
    def broken_metrics(*args, **kwargs):
        raise RuntimeError("metrics cannot start")

    monkeypatch.setattr(server, "build_metrics", broken_metrics)
    monkeypatch.setattr(RecordingStore, "closed_stores", [])
    app = _serve(server, tmp_path, "state:\n  backend: recording\n")
    with pytest.raises(RuntimeError, match="metrics cannot start"):
        with TestClient(app):
            pass
    assert len(RecordingStore.closed_stores) == 1
    assert app.state.state_store is None


def test_a_start_refused_for_nothing_to_route_into_closes_the_store(
    server, tmp_path, fake_backends, monkeypatch
):
    monkeypatch.setattr(RecordingStore, "closed_stores", [])
    app = _serve(server, tmp_path, "state:\n  backend: recording\n", routable=False)
    with pytest.raises(ValueError, match="Nothing to route into"):
        with TestClient(app):
            pass
    assert len(RecordingStore.closed_stores) == 1
    assert app.state.state_store is None


def test_sqlite_is_a_file_backend_installed_by_the_state_extra():
    spec = registry.BACKENDS["sqlite"]
    assert (spec.target, spec.extra, spec.uses_path) == (
        "routellm.state.kit:SqliteStore",
        "state",
        True,
    )


def test_sqlite_without_the_extra_stops_startup_naming_it(server, tmp_path, monkeypatch):
    # Stands in for an install without the extra, whatever is installed here.
    for name in ("hop_top_kit", "hop_top_kit.kv"):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "routellm.state.kit", raising=False)
    app = _serve(server, tmp_path, "state:\n  backend: sqlite\n  path: data/state.db\n")
    with pytest.raises(ConfigError, match=r"pip install 'routellm\[state\]'"):
        with TestClient(app):
            pass


def test_a_controller_built_without_a_store_gets_a_memory_one():
    from routellm.controller import Controller

    controller = Controller(routers=["random"], strong_model="big", weak_model="small")
    assert controller.state_store.backend == "memory"
