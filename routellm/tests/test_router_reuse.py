"""Router instances whose build inputs did not change are reused across a reload.

The reload is run in process through `build_runtime` and `carry_state`,
the steps `reload_config` takes, with fake routers registered under
their own names: a constructor that counts its loads stands in for
loading weights. No model is downloaded and no signal is sent.
"""

import asyncio
import gc
import importlib.util
import json
import os
import threading
import weakref
from pathlib import Path
from typing import ClassVar

import pytest

from routellm import router_reuse
from routellm.reload import carry_state
from routellm.routers.base import Router
from routellm.routers.registry import ROUTER_CLS as REGISTRY
from routellm.routers.routers import ROUTER_CLS
from routellm.scoring import run_async
from routellm.types import ModelPair

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_S = 10  # a wait that times out means the behaviour under test is broken
PAIR = ModelPair(strong="big", weak="small")


class Loads:
    """Every constructor call of the fake routers, in order."""

    calls: ClassVar[list] = []


class Fake(Router):
    """Scores `score`; serial unless a subclass opts into concurrency."""

    REUSE_ACROSS_RELOADS = True

    def __init__(self, checkpoint="ckpt-a", score=0.5, fail=False):
        if fail:
            raise RuntimeError("checkpoint failed to load")
        Loads.calls.append((type(self).__name__, checkpoint, score))
        self.checkpoint = checkpoint
        self.score = score
        self.gate: threading.Event | None = None
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def calculate_strong_win_rate(self, prompt):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if self.gate is not None:
                assert self.gate.wait(GUARD_S), "gate never opened"
            return self.score
        finally:
            with self._lock:
                self.active -= 1


class Other(Fake):
    REUSE_ACROSS_RELOADS = True


class NotOptedIn(Fake):
    REUSE_ACROSS_RELOADS = False


class Inherits(Fake):
    """Opted in only through its parent, which does not count."""


#: Read by `ReadsAGlobal` at construction, outside its arguments.
OUTSIDE = {"weights": "v1"}


class ReadsAGlobal(Fake):
    REUSE_ACROSS_RELOADS = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.weights = OUTSIDE["weights"]


@pytest.fixture
def server(monkeypatch):
    import sys

    argv = sys.argv
    sys.argv = ["routellm.openai_server"]
    try:
        import routellm.openai_server as module
    finally:
        sys.argv = argv
    return module


@pytest.fixture
def world(tmp_path, monkeypatch, server):
    """A config file, settings naming it, and the fake routers registered."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_SYSTEM_CONFIG", str(tmp_path / "absent.yaml"))
    monkeypatch.delenv("ROUTELLM_CONFIG", raising=False)
    routers = (("fake", Fake), ("other", Other), ("plain", NotOptedIn), ("inherits", Inherits))
    for name, cls in (*routers, ("global", ReadsAGlobal)):
        monkeypatch.setitem(ROUTER_CLS, name, cls)
    Loads.calls.clear()
    path = tmp_path / "config.json"
    settings = server.ServerSettings(config=str(path), no_user_config=True, routers=["fake"])
    return _World(server, path, settings)


class _World:
    def __init__(self, server, path, settings):
        self.server = server
        self.path = path
        self.settings = settings

    def write(self, fake=None, other=None, plain=None, extra_tiers=(), **sections):
        config = {
            "endpoints": {"big": {"model": "m_big"}, "small": {"model": "m_small"}},
            "tiers": {"default": {"strong": "big", "weak": "small"}},
            "cache": {"enabled": False},
        }
        for name, section in (
            ("fake", fake),
            ("other", other),
            ("plain", plain),
            *sections.items(),
        ):
            if section is not None:
                config[name] = section
        for name in extra_tiers:
            config["tiers"][f"t_{name}"] = {
                "router": name,
                "threshold": 0.5,
                "strong": "big",
                "weak": "small",
            }
        self.path.write_text(json.dumps(config))

    def build(self, previous=None):
        return self.server.build_runtime(self.settings, previous)

    def reload(self, previous):
        """What `reload_config` does around the swap: build, then carry state."""
        built = self.build(previous)
        carry_state(previous.controller, built.controller)
        return built


def _score(controller, router, prompt="p"):
    return run_async(controller._run_router(router, 0.5, prompt, PAIR), controller._scorer)


# --- the build key ----------------------------------------------------------


def test_the_key_ignores_argument_order_and_tells_types_apart():
    key = router_reuse.router_key
    assert key(Fake, {"a": 1, "b": [1, 2]}) == key(Fake, {"b": [1, 2], "a": 1})
    assert key(Fake, {"a": {"x": 1, "y": 2}}) == key(Fake, {"a": {"y": 2, "x": 1}})
    variants = [1, 1.0, True, "1", [1], (1,), None]
    keys = [key(Fake, {"a": v}) for v in variants]
    assert len(set(keys)) == len(variants)
    assert key(Fake, {"a": 1}) != key(Other, {"a": 1})


def test_an_argument_with_no_stable_form_gives_no_key():
    assert router_reuse.router_key(Fake, {"transport": object()}) is None
    assert router_reuse.router_key(Fake, {"cb": lambda: 1}) is None
    assert router_reuse.router_key(Fake, {"nested": {"deep": [object()]}}) is None
    assert router_reuse.router_key(Fake, {"bad": {1: "non-str key"}}) is None


def test_a_local_checkpoint_rewritten_in_place_changes_the_key(tmp_path):
    ckpt = tmp_path / "model.bin"
    ckpt.write_bytes(b"weights-1")
    before = router_reuse.router_key(Fake, {"checkpoint": str(ckpt)})
    assert router_reuse.router_key(Fake, {"checkpoint": str(ckpt)}) == before
    os.utime(ckpt, ns=(1, 1))
    assert router_reuse.router_key(Fake, {"checkpoint": str(ckpt)}) != before


def test_a_file_changed_inside_a_checkpoint_directory_changes_the_key(tmp_path):
    ckpt = tmp_path / "ckpt"
    (ckpt / "sub").mkdir(parents=True)
    (ckpt / "sub" / "weights.bin").write_bytes(b"1")
    before = router_reuse.router_key(Fake, {"checkpoint": str(ckpt)})
    (ckpt / "sub" / "weights.bin").write_bytes(b"22")
    assert router_reuse.router_key(Fake, {"checkpoint": str(ckpt)}) != before


def test_a_hub_id_that_starts_naming_a_local_path_changes_the_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = router_reuse.router_key(Fake, {"checkpoint": "org/model"})
    (tmp_path / "org" / "model").mkdir(parents=True)
    assert router_reuse.router_key(Fake, {"checkpoint": "org/model"}) != before


def test_a_loading_variable_changes_the_key_and_the_key_holds_no_value(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-one")
    before = router_reuse.router_key(Fake, {})
    monkeypatch.setenv("HF_TOKEN", "hf-two")
    after = router_reuse.router_key(Fake, {})
    assert before != after
    assert "hf-two" not in repr(after)


def test_a_variable_a_library_sets_on_import_leaves_the_key_alone(monkeypatch):
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    before = router_reuse.router_key(Fake, {})
    # What importing scikit-learn does.
    monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", "True")
    monkeypatch.setenv("KMP_INIT_AT_FORK", "FALSE")
    assert router_reuse.router_key(Fake, {}) == before


def test_a_library_setting_variables_between_start_and_reload_still_reuses(world, monkeypatch):
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    world.write(fake={})
    first = world.build()
    monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", "True")
    assert world.reload(first).controller.routers["fake"] is first.controller.routers["fake"]


def test_an_environment_changing_while_read_gives_no_key(monkeypatch):
    def changing():
        raise RuntimeError("dictionary changed size during iteration")

    monkeypatch.setattr(os.environ, "copy", changing)
    with pytest.raises(router_reuse.Unkeyable, match="kept changing"):
        router_reuse.build_key(Fake, {})


# --- fingerprints -------------------------------------------------------------


def test_a_file_rewritten_with_its_size_and_mtime_kept_changes_the_key(tmp_path):
    ckpt = tmp_path / "model.bin"
    ckpt.write_bytes(b"weights-1")
    st = ckpt.stat()
    before = router_reuse.router_key(Fake, {"checkpoint": str(ckpt)})
    ckpt.write_bytes(b"weights-2")
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert router_reuse.router_key(Fake, {"checkpoint": str(ckpt)}) != before


def test_a_file_behind_a_symlinked_directory_is_fingerprinted(tmp_path):
    target = tmp_path / "blobs"
    target.mkdir()
    (target / "weights.bin").write_bytes(b"1")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "snapshot").symlink_to(target, target_is_directory=True)
    before = router_reuse.router_key(Fake, {"checkpoint": str(ckpt)})
    (target / "weights.bin").write_bytes(b"22")
    assert router_reuse.router_key(Fake, {"checkpoint": str(ckpt)}) != before


@pytest.mark.parametrize("broken", ["cycle", "dangling", "unreadable"])
def test_a_tree_that_cannot_be_fingerprinted_gives_no_key(tmp_path, broken):
    ckpt = tmp_path / "ckpt"
    (ckpt / "sub").mkdir(parents=True)
    if broken == "cycle":
        (ckpt / "sub" / "loop").symlink_to(ckpt, target_is_directory=True)
    elif broken == "dangling":
        (ckpt / "gone").symlink_to(tmp_path / "nowhere")
    else:
        if os.geteuid() == 0:
            pytest.skip("root reads every directory")
        (ckpt / "sub").chmod(0)
    try:
        with pytest.raises(router_reuse.Unkeyable, match="'checkpoint'"):
            router_reuse.build_key(Fake, {"checkpoint": str(ckpt)})
    finally:
        (ckpt / "sub").chmod(0o755)


def test_the_entry_cap_stops_a_listing_before_it_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(router_reuse, "MAX_DIR_ENTRIES", 5)
    listed = []

    class Endless:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            for n in range(1000):
                assert n < 10, "the whole directory was listed before the cap applied"
                listed.append(n)
                yield type("Entry", (), {"name": f"f{n}"})()

    with monkeypatch.context() as patched:
        patched.setattr(router_reuse.os, "scandir", lambda path: Endless())
        with pytest.raises(router_reuse.Unkeyable, match="more than 5 entries"):
            router_reuse.build_key(Fake, {"checkpoint": str(tmp_path)})
    assert len(listed) == 6


def test_a_revision_downloaded_into_the_hub_cache_changes_the_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    nothing_cached = router_reuse.router_key(Fake, {"checkpoint": "org/model"})
    assert router_reuse.router_key(Fake, {"checkpoint": "org/model"}) == nothing_cached
    refs = cache / "models--org--model" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("aaaa")
    first = router_reuse.router_key(Fake, {"checkpoint": "org/model"})
    assert first != nothing_cached
    (refs / "main").write_text("bbbb")
    assert router_reuse.router_key(Fake, {"checkpoint": "org/model"}) != first


def _shipped_router_classes():
    """The shipped router classes, loaded apart from the conftest stub."""
    saved = dict(REGISTRY)
    REGISTRY.clear()
    try:
        path = REPO_ROOT / "routellm" / "routers" / "routers.py"
        spec = importlib.util.spec_from_file_location("_real_routers_for_reuse", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return dict(REGISTRY)
    finally:
        REGISTRY.clear()
        REGISTRY.update(saved)


def test_only_audited_routers_opt_into_reuse():
    assert Router.REUSE_ACROSS_RELOADS is False
    shipped = _shipped_router_classes()
    opted = {name for name, cls in shipped.items() if router_reuse.reusable(cls)}
    assert opted == {"random", "bert", "mf", "sw_ranking", "causal_llm"}


# --- reuse across a reload ---------------------------------------------------


def test_an_unchanged_config_reuses_every_router_without_loading_it_again(world):
    world.write(fake={"checkpoint": "a"}, other={"score": 0.25}, extra_tiers=["other"])
    first = world.build()
    assert len(Loads.calls) == 2
    second = world.reload(first)
    assert second.controller is not first.controller
    assert second.controller.routers["fake"] is first.controller.routers["fake"]
    assert second.controller.routers["other"] is first.controller.routers["other"]
    assert len(Loads.calls) == 2


@pytest.mark.parametrize(
    "change",
    [{"checkpoint": "b"}, {"score": 0.75}],
    ids=["checkpoint", "threshold"],
)
def test_a_changed_argument_rebuilds_that_router_and_reuses_the_others(world, change):
    world.write(fake={"checkpoint": "a", "score": 0.5}, other={}, extra_tiers=["other"])
    first = world.build()
    world.write(fake={"checkpoint": "a", "score": 0.5, **change}, other={}, extra_tiers=["other"])
    second = world.reload(first)
    rebuilt = second.controller.routers["fake"]
    assert rebuilt is not first.controller.routers["fake"]
    assert second.controller.routers["other"] is first.controller.routers["other"]
    assert Loads.calls[-1][0] == "Fake" and len(Loads.calls) == 3
    for arg, value in change.items():
        assert getattr(rebuilt, arg) == value


def test_a_router_not_opted_in_is_rebuilt_even_when_unchanged(world):
    world.write(plain={}, extra_tiers=["plain"])
    first = world.build()
    second = world.reload(first)
    assert second.controller.routers["plain"] is not first.controller.routers["plain"]
    assert second.controller.routers["fake"] is first.controller.routers["fake"]


def test_an_opt_in_inherited_from_a_parent_does_not_count(world):
    world.write(inherits={}, extra_tiers=["inherits"])
    first = world.build()
    assert first.controller.router_keys["inherits"] is None  # never keyed
    second = world.reload(first)
    assert second.controller.routers["inherits"] is not first.controller.routers["inherits"]


def test_a_router_with_no_build_key_is_rebuilt_and_says_why(world, caplog):
    from routellm.controller import Controller
    from routellm.endpoints import EndpointRegistry

    world.write()
    registry = EndpointRegistry.from_config(json.loads(world.path.read_text()))
    transport = object()  # the same object both times, still no stable form

    def build(previous=None):
        return Controller(
            routers=["fake"],
            config={"fake": {"checkpoint": transport}},
            endpoints=registry,
            catalog_offline=True,
            reuse_routers_of=previous,
        )

    first = build()
    assert first.router_keys["fake"] is None
    with caplog.at_level("INFO", logger="routellm.controller"):
        second = build(first)
    assert second.routers["fake"] is not first.routers["fake"]
    assert "router fake built anew: no build key: argument 'checkpoint' has no stable form" in (
        caplog.text
    )


def test_a_checkpoint_tree_over_the_entry_cap_is_rebuilt_and_says_why(
    world, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(router_reuse, "MAX_DIR_ENTRIES", 2)
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    for n in range(3):
        (ckpt / f"shard-{n}").write_bytes(b"w")
    world.write(fake={"checkpoint": str(ckpt)})
    first = world.build()
    with caplog.at_level("INFO", logger="routellm.controller"):
        second = world.reload(first)
    assert second.controller.routers["fake"] is not first.controller.routers["fake"]
    assert "names a tree of more than 2 entries" in caplog.text


def test_each_rebuild_on_a_reload_logs_one_line_with_its_reason(world, caplog):
    world.write(fake={"score": 0.5}, plain={}, extra_tiers=["plain"])
    first = world.build()
    world.write(fake={"score": 0.7}, plain={}, other={}, extra_tiers=["plain", "other"])
    with caplog.at_level("INFO", logger="routellm.controller"):
        world.reload(first)
    lines = sorted(r.getMessage() for r in caplog.records if "built anew" in r.getMessage())
    assert lines == [
        "router fake built anew: its build inputs changed",
        "router other built anew: it is new in this config",
        "router plain built anew: its class does not opt into reuse",
    ]


def test_an_input_read_outside_the_arguments_is_not_seen_which_is_why_reuse_is_opt_in(
    world, monkeypatch
):
    # Documents the limit of the build key, not a wish: a router whose
    # construction reads anything no argument names must not opt in.
    monkeypatch.setitem(OUTSIDE, "weights", "v1")
    world.write(extra_tiers=["global"])
    first = world.build()
    monkeypatch.setitem(OUTSIDE, "weights", "v2")
    second = world.reload(first)
    assert second.controller.routers["global"] is first.controller.routers["global"]
    assert second.controller.routers["global"].weights == "v1"


def test_a_removed_router_is_dropped_once_the_old_runtime_is_gone(world):
    world.write(other={}, extra_tiers=["other"])
    first = world.build()
    gone = weakref.ref(first.controller.routers["other"])
    world.write()
    second = world.reload(first)
    assert "other" not in second.controller.routers
    # A request still on the old runtime keeps the router it routes with.
    assert asyncio.run(_score(first.controller, "other"))[0] == PAIR.strong
    del first
    gc.collect()
    assert gone() is None


def test_a_rejected_reload_leaves_the_running_routers_untouched(world):
    world.write(fake={"checkpoint": "a"}, other={}, extra_tiers=["other"])
    first = world.build()
    asyncio.run(_score(first.controller, "fake"))  # its executor exists before the reload
    routers = dict(first.controller.routers)
    keys = dict(first.controller.router_keys)
    state = {name: dict(vars(r)) for name, r in routers.items()}
    serial = dict(first.controller._scorer._serial)

    world.write(fake={"checkpoint": "a"}, other={"fail": True}, extra_tiers=["other"])
    with pytest.raises(RuntimeError, match="checkpoint failed to load"):
        world.build(first)

    assert all(first.controller.routers[n] is r for n, r in routers.items())
    assert set(first.controller.routers) == set(routers)
    assert first.controller.router_keys == keys
    assert {name: dict(vars(r)) for name, r in routers.items()} == state
    assert first.controller._scorer._serial == serial
    assert len(Loads.calls) == 2
    # The next good reload still finds the unchanged router reusable.
    world.write(fake={"checkpoint": "a"}, other={}, extra_tiers=["other"])
    assert world.reload(first).controller.routers["fake"] is routers["fake"]


def test_a_request_in_flight_finishes_on_the_router_it_started_with(world):
    world.write(fake={"score": 0.9})
    first = world.build()
    old = first.controller.routers["fake"]
    old.gate = threading.Event()

    async def scenario():
        in_flight = asyncio.ensure_future(_score(first.controller, "fake"))
        await asyncio.sleep(0.05)
        world.write(fake={"score": 0.1})
        second = await asyncio.to_thread(world.reload, first)
        new_pick = await _score(second.controller, "fake")
        old.gate.set()
        return await asyncio.wait_for(in_flight, GUARD_S), new_pick, second

    old_pick, new_pick, second = asyncio.run(scenario())
    assert second.controller.routers["fake"] is not old
    assert old_pick == (PAIR.strong, 0.9)
    assert new_pick == (PAIR.weak, 0.1)


def test_a_reused_serial_router_never_scores_for_both_runtimes_at_once(world):
    world.write(fake={})
    first = world.build()
    shared = first.controller.routers["fake"]
    shared.gate = threading.Event()

    async def scenario():
        in_flight = asyncio.ensure_future(_score(first.controller, "fake"))
        await asyncio.sleep(0.05)
        second = await asyncio.to_thread(world.reload, first)
        assert second.controller.routers["fake"] is shared
        after = asyncio.ensure_future(_score(second.controller, "fake"))
        await asyncio.sleep(0.1)
        started_early = shared.active > 1 or after.done()
        shared.gate.set()
        await asyncio.wait_for(asyncio.gather(in_flight, after), GUARD_S)
        return started_early

    assert asyncio.run(scenario()) is False
    assert shared.peak == 1
