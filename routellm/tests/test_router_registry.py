"""Tests for the torch-free router registry.

The root conftest stubs `routellm.routers.routers` (it imports torch at
module level), so these tests import `routellm.routers.registry`
directly: that module is real, torch-free, and holds the backing dict
the stubbed module re-exports.
"""

import importlib
import logging
import sys
import textwrap
from contextlib import contextmanager

import pytest

from routellm.routers import registry
from routellm.routers.base import Router
from routellm.routers.registry import (
    ROUTER_CLS,
    discovery_failures,
    get_router_class,
    name_for,
    register_router,
    reset_registry,
    router_names,
)
from routellm.types import ModelPair


class DummyRouter:
    """Minimal stand-in class; registration never instantiates."""


class OtherRouter:
    """Second stand-in, for replace and reverse-lookup tests."""


class LateRouter(Router):
    """Real Router subclass registered after import, for __str__."""

    def calculate_strong_win_rate(self, prompt):
        return 0.5


class FakeEntryPoint:
    """Stand-in for importlib.metadata.EntryPoint."""

    def __init__(self, name, loader):
        self.name = name
        self._loader = loader

    def load(self):
        return self._loader()


def _broken_load():
    raise ImportError("no module named 'nope'")


@contextmanager
def isolated_router_registry():
    """Empty the registry and failures; on exit, put the saved content back.

    `ROUTER_CLS` is cleared and refilled in place, never rebound, since
    `routellm.routers.routers` re-exports the same dict. A module first
    imported inside the window registers into the empty registry and
    stays imported, so its `register_router` never runs again: such
    registrations are carried into the restored registry. What a test
    registers itself (its module was loaded before) is dropped.
    """
    saved_cls = dict(ROUTER_CLS)
    saved_failures = dict(discovery_failures)
    loaded = set(sys.modules)
    reset_registry()
    try:
        yield
    finally:
        new = set(sys.modules) - loaded
        carried = {name: cls for name, cls in ROUTER_CLS.items() if cls.__module__ in new}
        reset_registry()
        ROUTER_CLS.update(saved_cls)
        discovery_failures.update(saved_failures)
        for name, cls in carried.items():
            ROUTER_CLS.setdefault(name, cls)
            discovery_failures.pop(name, None)


@pytest.fixture(autouse=True)
def clean_registry():
    """Run each test on a clean registry, restored after."""
    with isolated_router_registry():
        yield


@pytest.fixture
def fake_entry_points(monkeypatch):
    """Patch entry_points in the registry namespace with given endpoints."""

    def install(*eps):
        def fake(group=None):
            assert group == "routellm.routers"
            return list(eps)

        monkeypatch.setattr(registry, "entry_points", fake)

    return install


def test_register_get_names_round_trip():
    assert register_router("dummy", DummyRouter) is DummyRouter

    assert get_router_class("dummy") is DummyRouter
    assert router_names() == ["dummy"]
    assert name_for(DummyRouter) == "dummy"


def test_router_names_sorted():
    register_router("zeta", DummyRouter)
    register_router("alpha", OtherRouter)

    assert router_names() == ["alpha", "zeta"]


def test_duplicate_name_raises():
    register_router("dummy", DummyRouter)

    with pytest.raises(ValueError, match="dummy"):
        register_router("dummy", OtherRouter)

    assert get_router_class("dummy") is DummyRouter


def test_replace_overrides():
    register_router("dummy", DummyRouter)

    register_router("dummy", OtherRouter, replace=True)

    assert get_router_class("dummy") is OtherRouter


def test_empty_name_raises():
    with pytest.raises(ValueError):
        register_router("", DummyRouter)


def test_non_class_raises():
    with pytest.raises(ValueError):
        register_router("dummy", lambda: None)


def test_decorator_form_registers():
    @register_router("decorated")
    class Decorated:
        pass

    assert get_router_class("decorated") is Decorated
    assert name_for(Decorated) == "decorated"


def test_name_for_unregistered_raises():
    with pytest.raises(KeyError):
        name_for(DummyRouter)


def test_unknown_name_error_lists_registered():
    register_router("dummy", DummyRouter)

    with pytest.raises(KeyError) as excinfo:
        get_router_class("missing")

    assert "dummy" in str(excinfo.value)


def test_discover_registers_good_and_records_broken(fake_entry_points, caplog):
    fake_entry_points(
        FakeEntryPoint("good", lambda: DummyRouter),
        FakeEntryPoint("broken", _broken_load),
    )
    caplog.set_level(logging.WARNING, logger="routellm.routers.registry")

    registered = registry.discover_routers()

    assert registered == ["good"]
    assert get_router_class("good") is DummyRouter
    assert "broken" in discovery_failures
    assert "ImportError" in discovery_failures["broken"]
    assert any("broken" in record.message for record in caplog.records)


def test_discover_twice_is_idempotent(fake_entry_points):
    fake_entry_points(FakeEntryPoint("good", lambda: DummyRouter))

    first = registry.discover_routers()
    second = registry.discover_routers()

    assert first == ["good"]
    assert second == []
    assert router_names() == ["good"]


def test_unknown_name_error_lists_discovery_failure(fake_entry_points):
    fake_entry_points(FakeEntryPoint("broken", _broken_load))
    registry.discover_routers()

    with pytest.raises(KeyError) as excinfo:
        get_router_class("broken")

    assert "no module named" in str(excinfo.value)


def test_router_cls_is_backing_dict():
    from routellm.routers.registry import ROUTER_CLS as reimported

    assert reimported is ROUTER_CLS

    register_router("late", DummyRouter)

    assert ROUTER_CLS["late"] is DummyRouter


def test_str_of_late_registered_instance():
    register_router("late", LateRouter)

    assert str(LateRouter()) == "late"


# ---------------------------------------------------------------------------
# Router.route / route_with_score agreement
# ---------------------------------------------------------------------------


class _ScoringRouter(Router):
    """Router with a fixed score that counts how often it is asked."""

    def __init__(self, win_rate):
        self.win_rate = win_rate
        self.calls = 0

    def calculate_strong_win_rate(self, prompt):
        self.calls += 1
        return self.win_rate


@pytest.mark.parametrize(
    ("win_rate", "threshold", "expected"),
    [
        (0.9, 0.5, "strong"),
        (0.1, 0.5, "weak"),
        (0.5, 0.5, "strong"),
    ],
)
def test_route_agrees_with_route_with_score(win_rate, threshold, expected):
    pair = ModelPair(strong="strong", weak="weak")

    model, score = _ScoringRouter(win_rate).route_with_score("prompt", threshold, pair)

    assert model == expected
    assert score == win_rate
    assert _ScoringRouter(win_rate).route("prompt", threshold, pair) == expected


def test_route_with_score_scores_once():
    router = _ScoringRouter(0.9)

    router.route_with_score("prompt", 0.5, ModelPair(strong="s", weak="w"))

    assert router.calls == 1


def test_route_only_subclass_reports_no_score():
    class RouteOnly(Router):
        def calculate_strong_win_rate(self, prompt):
            raise AssertionError("a route-only router must not be scored")

        def route(self, prompt, threshold, routed_pair):
            return routed_pair.weak

    model, score = RouteOnly().route_with_score("prompt", 0.5, ModelPair(strong="s", weak="w"))

    assert model == "w"
    assert score is None


def test_scoring_a_prompt_leaves_the_router_untouched():
    """Scoring must not add or remove attributes on the instance.

    A router instance is shared across requests, so anything that
    instruments it in place is unsafe once two requests overlap.
    """
    router = _ScoringRouter(0.9)

    router.route_with_score("prompt", 0.5, ModelPair(strong="s", weak="w"))

    # The scorer must still resolve to the class attribute: an instance
    # entry means the call instrumented the object in place.
    assert "calculate_strong_win_rate" not in vars(router)
    assert "route" not in vars(router)


def test_route_calling_super_does_not_recurse():
    """A subclass delegating to `super().route` must not recurse.

    The pick comes back correctly, scored once. The reported win rate
    is None: overriding `route` at all means the subclass owns the
    decision, and the base `route` hands back only the model name, so
    there is no score to carry out. A subclass wanting its score
    reported overrides `route_with_score` instead.
    """

    class SuperDelegating(_ScoringRouter):
        def route(self, prompt, threshold, routed_pair):
            return super().route(prompt, threshold, routed_pair)

    router = SuperDelegating(0.9)
    pair = ModelPair(strong="s", weak="w")

    assert router.route("prompt", 0.5, pair) == "s"
    assert router.route_with_score("prompt", 0.5, pair) == ("s", None)
    assert router.calls == 2


def test_a_module_first_imported_in_an_isolated_window_stays_registered(tmp_path, monkeypatch):
    (tmp_path / "late_router_mod.py").write_text(
        textwrap.dedent(
            """
            from routellm.routers.registry import register_router

            @register_router("late_mod")
            class LateModRouter:
                pass
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    try:
        with isolated_router_registry():
            register_router("own", DummyRouter)
            importlib.import_module("late_router_mod")
            assert set(ROUTER_CLS) == {"own", "late_mod"}
        assert ROUTER_CLS["late_mod"].__module__ == "late_router_mod"
        assert "own" not in ROUTER_CLS
    finally:
        ROUTER_CLS.pop("late_mod", None)
        sys.modules.pop("late_router_mod", None)
