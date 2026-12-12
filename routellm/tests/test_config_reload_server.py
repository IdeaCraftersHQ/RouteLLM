"""Config reload on SIGHUP, through the real server process.

Each case starts `python -m routellm.openai_server` in a subprocess
against fake upstreams on the loopback interface, rewrites its config
and sends the process a real SIGHUP. What the server did is read from
its answers and its log.
"""

import hashlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from routellm.tests.audit_fixture import audit_section
from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.subproc import SUBPROCESS_TIMEOUT, WAIT_DEADLINE

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform"),
]

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY_A, KEY_B, KEY_C = "sk-reload-aaaa", "sk-reload-bbbb", "sk-reload-cccc"
MESSAGES = [{"role": "user", "content": "hello"}]
APPLIED = "config reload applied"
REJECTED = "config reload rejected"
SERVE = [sys.executable, "-m", "routellm.openai_server", "--routers", "random"]


def sha(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def write(path: Path, data) -> None:
    """Replace `path` in one step, so the server never reads half of it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data if isinstance(data, str) else json.dumps(data))
    os.replace(tmp, path)


def keys_text(*pairs) -> str:
    rows = "".join(
        f'  - key_sha256: "{sha(k)}"\n    principal: {p}\n    kind: user\n' for k, p in pairs
    )
    return "keys:\n" + rows


def endpoint(up: FakeUpstream, name: str, **extra) -> dict:
    return {
        "model": f"openai/model-{name}",
        "api_base": up.base,
        "api_key_env": "FAKE_KEY",
        "extra": {"max_retries": 0},
        **extra,
    }


def tier(strong: str, weak: str, threshold: float = 0.0) -> dict:
    return {"router": "random", "threshold": threshold, "strong": strong, "weak": weak}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """One server process, its log, and requests to it."""

    def __init__(self, tmp_path: Path, *args: str, env=None):
        self.port = free_port()
        self.log = tmp_path / "server.log"
        self._out = open(self.log, "w")
        self.proc = subprocess.Popen(
            [*SERVE, "--verbose", "--port", str(self.port), *args],
            cwd=REPO_ROOT,
            stdout=self._out,
            stderr=subprocess.STDOUT,
            env=server_env(tmp_path, **(env or {})),
        )
        self._until(self._healthy, "the server to answer /health")

    def _healthy(self) -> bool:
        if self.proc.poll() is not None:
            raise AssertionError(f"server exited {self.proc.returncode}:\n{self.text()[-3000:]}")
        try:
            return self.request("GET", "/health")[0] == 200
        except OSError:
            return False

    def _until(self, check, what: str, deadline: float = SUBPROCESS_TIMEOUT):
        end = time.monotonic() + deadline
        while time.monotonic() < end:
            if check():
                return
            time.sleep(0.05)
        raise AssertionError(f"timed out waiting for {what}:\n{self.text()[-3000:]}")

    def text(self) -> str:
        return self.log.read_text()

    def lines(self, needle: str) -> list[str]:
        return [ln for ln in self.text().splitlines() if needle in ln]

    def wait_for(self, needle: str, count: int = 1) -> list[str]:
        self._until(lambda: len(self.lines(needle)) >= count, repr(needle), WAIT_DEADLINE)
        return self.lines(needle)

    def hup(self, pid: int | None = None) -> None:
        os.kill(pid or self.proc.pid, signal.SIGHUP)

    def connect(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=SUBPROCESS_TIMEOUT)

    def request(self, method, path, body=None, key=None, headers=None):
        conn = self.connect()
        hdrs = {"content-type": "application/json", **(headers or {})}
        if key:
            hdrs["authorization"] = f"Bearer {key}"
        conn.request(method, path, json.dumps(body) if body is not None else None, hdrs)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, (json.loads(data) if data else None)

    def chat(self, key=None, model="default", **headers):
        status, body = self.request(
            "POST", "/v1/chat/completions", {"model": model, "messages": MESSAGES}, key, headers
        )
        text = body["choices"][0]["message"]["content"] if status == 200 else None
        return status, text

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._out.close()


def server_env(tmp_path: Path, **extra) -> dict:
    return {
        "PYTHONPATH": str(REPO_ROOT),
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "FAKE_KEY": "sk-fake",
        **extra,
    }


@pytest.fixture
def world(tmp_path):
    """Two upstreams, a config and keys file under `tmp_path`, and a way to start a server."""
    ups = {"a": FakeUpstream("A"), "b": FakeUpstream("B")}
    started = []

    def config(strong="a", weak="b", auth=True, price_a=None, embed_price=None, **more):
        cfg = {
            "endpoints": {name: endpoint(up, name) for name, up in ups.items()},
            "tiers": {"default": tier(strong, weak)},
            "cache": {"enabled": False},
            **more,
        }
        if auth:
            cfg["auth"] = {"keys_file": str(tmp_path / "keys.yaml")}
        if price_a is not None:
            cfg["endpoints"]["a"]["price"] = {"input": price_a, "output": price_a}
        if embed_price is not None:
            cfg["endpoints"]["e"] = endpoint(
                ups["a"],
                "e",
                capabilities={"embeddings": True},
                price={"input": embed_price, "output": 0.0},
            )
        return cfg

    def start(cfg, *args, keys=((KEY_A, "team-a"),), **kw):
        write(tmp_path / "keys.yaml", keys_text(*keys))
        write(tmp_path / "config.json", cfg)
        srv = Server(tmp_path, "--config", str(tmp_path / "config.json"), *args, **kw)
        started.append(srv)
        return srv

    yield SimpleWorld(tmp_path, ups, config, start)
    for srv in started:
        srv.stop()
    for up in ups.values():
        if up.gate is not None:
            up.gate.set()


class SimpleWorld:
    def __init__(self, tmp_path, ups, config, start):
        self.tmp_path, self.ups, self.config, self.start = tmp_path, ups, config, start

    def rewrite(self, cfg, keys=None):
        if keys is not None:
            write(self.tmp_path / "keys.yaml", keys_text(*keys))
        write(self.tmp_path / "config.json", cfg)


# --- a good reload --------------------------------------------------------


def test_a_good_reload_serves_the_new_config_and_names_what_changed(world):
    srv = world.start(world.config())
    assert srv.chat(KEY_A) == (200, "hello from A")

    world.rewrite(world.config(strong="b", weak="a"))
    srv.hup()
    (line,) = srv.wait_for(APPLIED)
    assert line.endswith("config reload applied; changed: tiers")
    assert srv.chat(KEY_A) == (200, "hello from B")
    assert srv.proc.poll() is None


def test_a_change_only_a_restart_applies_is_reported_and_the_rest_applies(world):
    srv = world.start(world.config())
    world.rewrite(
        world.config(strong="b", weak="a", metrics={"enabled": True}, cache={"enabled": True})
    )
    srv.hup()
    srv.wait_for(APPLIED)
    (warning,) = srv.wait_for("needs a restart")
    assert "cache, metrics changed and needs a restart" in warning
    assert srv.chat(KEY_A) == (200, "hello from B")
    # Metrics stay off: they were off when the app started.
    assert srv.request("GET", "/metrics", key=KEY_A)[0] == 404


# --- a rejected reload ----------------------------------------------------


def test_a_rejected_reload_keeps_the_old_config_whole_and_says_why_as_a_start_would(world):
    srv = world.start(world.config())
    assert srv.chat(KEY_A) == (200, "hello from A")

    # Fails late, in the controller, after the keys file and the registry
    # were read: a tier names a router that does not exist.
    bad = world.config(strong="b", weak="a")
    bad["tiers"]["broken"] = {**tier("a", "b"), "router": "no-such-router"}
    world.rewrite(bad, keys=[(KEY_C, "team-c")])
    srv.hup()
    (line,) = srv.wait_for(REJECTED)

    # Nothing of the new config is in force: the old tier, the old key.
    assert srv.chat(KEY_A) == (200, "hello from A")
    assert srv.chat(KEY_C)[0] == 401
    assert srv.proc.poll() is None

    # The same message a fresh start on that config fails with.
    message = line.split("still serving the previous config: ", 1)[1]
    assert "no-such-router" in message
    fresh = subprocess.run(
        [*SERVE, "--port", str(free_port()), "--config", str(world.tmp_path / "config.json")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=server_env(world.tmp_path),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert fresh.returncode != 0
    assert message.split(": ", 1)[1] in fresh.stderr


# --- requests spanning a reload, and the keys file ------------------------


def test_requests_in_flight_finish_on_the_config_and_key_they_started_with(world):
    # `a` answers 3 + 3 tokens: 24e-6 USD at 4 per million, 48e-6 at 8.
    srv = world.start(world.config(price_a=4.0))
    gate = world.ups["a"].gate = threading.Event()

    # A stream that has started sending: headers and its first event are out.
    conn = srv.connect()
    body = {"model": "default", "messages": MESSAGES, "stream": True}
    conn.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(body),
        {"content-type": "application/json", "authorization": f"Bearer {KEY_A}"},
    )
    stream = conn.getresponse()
    assert stream.status == 200
    first = stream.readline()
    assert first.startswith(b"data: ")

    # A non-streamed request waiting on its upstream.
    plain = {}
    worker = threading.Thread(
        target=lambda: plain.update(
            out=srv.request(
                "POST", "/v1/chat/completions", {"model": "default", "messages": MESSAGES}, KEY_A
            )
        )
    )
    worker.start()
    deadline = time.monotonic() + WAIT_DEADLINE
    while len(world.ups["a"].hits) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(world.ups["a"].hits) == 2

    # Reload: the tier now goes to B, KEY_A is revoked and KEY_C is new.
    new = world.config(strong="b", weak="a", price_a=8.0)
    world.rewrite(new, keys=[(KEY_C, "team-c")])
    srv.hup()
    (line,) = srv.wait_for(APPLIED)
    assert "changed: auth, endpoints, tiers" in line
    assert worker.is_alive(), "the non-streamed request ended before the reload"

    assert srv.chat(KEY_A)[0] == 401
    assert srv.chat(KEY_C) == (200, "hello from B")

    gate.set()
    worker.join(WAIT_DEADLINE)
    status, answer = plain["out"]
    assert status == 200
    assert answer["choices"][0]["message"]["content"] == "hello from A"
    # Priced as the config it started on said, not the one it ended under.
    assert answer["routellm"]["cost_usd"] == pytest.approx(24e-6)

    rest = stream.read().decode()
    conn.close()
    events = [ln[6:] for ln in (first.decode() + rest).splitlines() if ln.startswith("data: ")]
    assert events[-1] == "[DONE]"
    text = "".join(
        (c.get("delta") or {}).get("content") or ""
        for e in events[:-1]
        for c in json.loads(e).get("choices") or []
    )
    assert text == "hello from A"
    assert len(world.ups["b"].hits) == 1  # only the request after the reload


def test_an_embedding_in_flight_finishes_on_the_config_it_started_with(world):
    srv = world.start(world.config(embed_price=4.0))
    body = {"model": "e", "input": "hello"}
    status, before = srv.request("POST", "/v1/embeddings", body, KEY_A)
    assert status == 200
    cost = before["routellm"]["cost_usd"]
    assert cost > 0

    gate = world.ups["a"].gate = threading.Event()
    held = {}
    worker = threading.Thread(
        target=lambda: held.update(out=srv.request("POST", "/v1/embeddings", body, KEY_A))
    )
    worker.start()
    deadline = time.monotonic() + WAIT_DEADLINE
    while len(world.ups["a"].hits) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(world.ups["a"].hits) == 2

    world.rewrite(world.config(embed_price=8.0), keys=[(KEY_C, "team-c")])
    srv.hup()
    srv.wait_for(APPLIED)
    assert worker.is_alive(), "the embedding request ended before the reload"
    gate.set()
    worker.join(WAIT_DEADLINE)

    status, answer = held["out"]
    assert status == 200
    assert answer["routellm"]["cost_usd"] == pytest.approx(cost)  # the old price
    status, after = srv.request("POST", "/v1/embeddings", body, KEY_C)
    assert status == 200
    assert after["routellm"]["cost_usd"] == pytest.approx(2 * cost)


# --- overlapping signals --------------------------------------------------


class Feeder:
    """A keys file that is a FIFO: every read of it waits until `feed` is called.

    A reload reads the keys file while it builds, so it is held mid-build
    for as long as the test likes.
    """

    def __init__(self, path: Path, text: str):
        os.mkfifo(path)
        self.path, self.text = path, text

    def feed(self):
        def write():
            with open(self.path, "w") as fifo:
                fifo.write(self.text)

        threading.Thread(target=write, daemon=True).start()


def test_signals_during_a_reload_are_folded_into_one_more_never_run_at_once(world, tmp_path):
    fifo = Feeder(tmp_path / "keys.fifo", keys_text((KEY_A, "team-a")))
    cfg = world.config(strong="a", weak="b", auth=False)
    cfg["auth"] = {"keys_file": str(fifo.path)}
    write(tmp_path / "config.json", cfg)
    fifo.feed()  # the start reads it once
    srv = Server(tmp_path, "--config", str(tmp_path / "config.json"))
    try:
        world.rewrite({**cfg, "tiers": {"default": tier("b", "a")}})
        srv.hup()
        srv.wait_for("config reload: started")
        # The reload is held reading the keys file: these arrive during it.
        srv.hup()
        srv.hup()
        srv.wait_for("another follows it")
        # Still serving the old config meanwhile.
        assert srv.chat(KEY_A) == (200, "hello from A")
        assert srv.lines(APPLIED) == []

        fifo.feed()  # the first reload ends; the folded one starts and reads again
        srv.wait_for("config reload: started", count=2)
        fifo.feed()
        srv.wait_for(APPLIED, count=2)
        events = [
            "start" if "config reload: started" in ln else "end"
            for ln in srv.text().splitlines()
            if "config reload: started" in ln or APPLIED in ln
        ]
        assert events == ["start", "end", "start", "end"]
        assert srv.chat(KEY_A) == (200, "hello from B")
    finally:
        srv.stop()


# --- quota counters across a limits change --------------------------------


PRICED = {"price": {"input": 1.0, "output": 1.0}}  # 3 + 3 tokens: 6e-6 USD a request


def test_quota_counters_persist_across_a_limits_change(tmp_path):
    a, b = FakeUpstream("A"), FakeUpstream("B")
    policy_file = tmp_path / "policy.json"

    def policy(budget):
        return {
            "classes": {
                "open": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]},
            },
            "principals": {"team-a": {"classes": ["open"], "limits": {"budget_usd": budget}}},
        }

    write(policy_file, policy(1e-5))
    write(tmp_path / "keys.yaml", keys_text((KEY_A, "team-a")))
    tags = {"tags": ["local", "jur:ca"], **PRICED}
    cfg = {
        "endpoints": {"a": endpoint(a, "a", **tags), "b": endpoint(b, "b", **tags)},
        "tiers": {"default": tier("a", "b", threshold=1.0)},
        "cache": {"enabled": False},
        "auth": {"keys_file": str(tmp_path / "keys.yaml")},
        "policy": str(policy_file),
        "audit": audit_section(tmp_path),
        "quota": {"path": str(tmp_path / "q" / "quota.db")},
    }
    write(tmp_path / "system.json", cfg)
    srv = Server(tmp_path, env={"ROUTELLM_SYSTEM_CONFIG": str(tmp_path / "system.json")})
    try:
        open_class = {"X-Data-Class": "open"}
        # Two requests (1.2e-5) cross a 1e-5 budget; the third is refused.
        assert [srv.chat(KEY_A, **open_class)[0] for _ in range(3)] == [200, 200, 429]

        # A higher budget admits one more on the same counters, not two.
        write(policy_file, policy(1.5e-5))
        srv.hup()
        (line,) = srv.wait_for(APPLIED)
        assert "changed: policy" in line
        assert [srv.chat(KEY_A, **open_class)[0] for _ in range(2)] == [200, 429]
        assert len(b.hits) == 3
    finally:
        srv.stop()


# --- workers --------------------------------------------------------------


def test_with_workers_each_worker_reloads_on_its_own_signal(world):
    srv = world.start(world.config(), "--workers", "2")
    srv._until(
        lambda: len(srv.lines("Application startup complete")) >= 2,
        "both workers",
        WAIT_DEADLINE,
    )
    pids = [int(m) for m in re.findall(r"Started server process \[(\d+)\]", srv.text())]
    assert len(pids) == 2 and srv.proc.pid not in pids

    world.rewrite(world.config(strong="b", weak="a"))
    for pid in pids:
        srv.hup(pid)
    assert len(srv.wait_for(APPLIED, count=2)) == 2
    assert {srv.chat(KEY_A) for _ in range(8)} == {(200, "hello from B")}

    # A rejected reload in a worker is not a failed start.
    good = world.config(strong="b", weak="a")
    bad = world.config(strong="b", weak="a")
    bad["tiers"]["broken"] = {**tier("a", "b"), "router": "no-such-router"}
    world.rewrite(bad)
    srv.hup(pids[0])
    srv.wait_for(REJECTED)
    assert srv.chat(KEY_A) == (200, "hello from B")

    # The supervisor's SIGHUP is uvicorn's own: it restarts the workers.
    world.rewrite(good)
    srv.hup()
    srv.wait_for("Received SIGHUP, restarting processes")
    srv._until(
        lambda: len(srv.lines("Application startup complete")) >= 4,
        "the restarted workers",
        WAIT_DEADLINE,
    )
    srv.proc.terminate()
    assert srv.proc.wait(60) == 0  # the startup-failure status (3) is for failed starts only


# --- the state store ------------------------------------------------------

_STORE_SCRIPT = r"""
import asyncio, json, logging, os, signal, sys

from routellm.state import Backend, MemoryStore, registry


class PutOnlyStore(MemoryStore):
    atomic = False  # cannot hold money or privacy state


registry.BACKENDS["putonly"] = Backend("putonly", "__main__:PutOnlyStore")

CONFIG = sys.argv[1]
BASE = {
    "endpoints": {
        "a": {"model": "openai/a", "api_base": "http://127.0.0.1:9/v1"},
        "b": {"model": "openai/b", "api_base": "http://127.0.0.1:9/v1"},
    },
    "tiers": {"default": {"router": "random", "threshold": 0.0, "strong": "a", "weak": "b"}},
    "cache": {"enabled": False},
    "state": {"backend": "putonly"},
}


def write(cfg):
    open(CONFIG + ".tmp", "w").write(json.dumps(cfg))
    os.replace(CONFIG + ".tmp", CONFIG)


lines = []
class Keep(logging.Handler):
    def emit(self, record):
        lines.append(record.getMessage())
logging.getLogger().addHandler(Keep())
logging.getLogger().setLevel(logging.INFO)

write(BASE)
sys.argv = ["x", "--config", CONFIG, "--routers", "random"]
import routellm.openai_server as server
app = server.create_app(server.ServerSettings.from_args(server.parse_args()))


async def reload(cfg):
    write(cfg)
    before = len(lines)
    os.kill(os.getpid(), signal.SIGHUP)
    while not any("config reload applied" in l or "config reload rejected" in l for l in lines[before:]):
        await asyncio.sleep(0.01)
    await app.state.reloader.wait()
    return [l for l in lines[before:] if "config reload" in l]


async def main():
    out = {}
    async with server.lifespan(app):
        store = app.state.state_store
        first = server.CONTROLLER

        out["good"] = await reload({**BASE, "tiers": {"default": {**BASE["tiers"]["default"], "strong": "b", "weak": "a"}}})
        out["good_same"] = app.state.state_store is store and server.CONTROLLER.state_store is store
        out["good_new_controller"] = server.CONTROLLER is not first

        out["restart"] = await reload({**BASE, "state": {"backend": "putonly", "prefix": "other/"}})
        out["restart_same"] = app.state.state_store is store and server.CONTROLLER.state_store is store

        serving = server.CONTROLLER
        budget = {"enabled": True, "budget_usd": 1.0}
        out["atomic"] = await reload({**BASE, "comparison": budget})
        out["atomic_kept"] = server.CONTROLLER is serving and app.state.state_store is store
        out["open_after_reject"] = not store.closed
    out["closed_at_shutdown"] = store.closed
    print("@@RESULT@@" + json.dumps(out))


asyncio.run(main())
"""


def test_the_state_store_is_opened_once_and_kept_by_every_reload(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", _STORE_SCRIPT, str(tmp_path / "config.json")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=server_env(tmp_path),
        timeout=SUBPROCESS_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    line = next(ln for ln in reversed(result.stdout.splitlines()) if "@@RESULT@@" in ln)
    out = json.loads(line.split("@@RESULT@@", 1)[1])

    assert any("applied; changed: tiers" in ln for ln in out["good"]), out["good"]
    assert out["good_same"] and out["good_new_controller"]

    assert any("applied" in ln for ln in out["restart"]), out["restart"]
    assert any("state changed and needs a restart" in ln for ln in out["restart"]), out["restart"]
    assert out["restart_same"]

    # A budget on a backend that cannot hold it: refused as a start would be.
    (rejected,) = [ln for ln in out["atomic"] if "rejected" in ln]
    assert "comparison_budget" in rejected and "putonly" in rejected
    assert out["atomic_kept"] and out["open_after_reject"]
    assert out["closed_at_shutdown"]


# --- per-request fallbacks ------------------------------------------------


def test_a_request_fallback_spanning_a_reload_keeps_its_permission_and_registry(tmp_path):
    a, b, c = FakeUpstream("A", "500"), FakeUpstream("B", "500"), FakeUpstream("C")
    policy_file = tmp_path / "policy.json"

    def policy(fallbacks):
        return {
            "classes": {"open": {"treatment": "raw", "reach": ["local"], "tiers": ["default"]}},
            "principals": {"team-a": {"classes": ["open"], "fallbacks": fallbacks}},
        }

    tags = {"tags": ["local", "jur:ca"]}

    def config(with_c=True):
        eps = {"a": endpoint(a, "a", **tags), "b": endpoint(b, "b", **tags)}
        if with_c:
            eps["c"] = endpoint(c, "c", **tags)
        return {
            "endpoints": eps,
            "tiers": {"default": tier("a", "b")},
            "cache": {"enabled": False},
            "resilience": {"max_retries": 0},
            "auth": {"keys_file": str(tmp_path / "keys.yaml")},
            "policy": str(policy_file),
            "audit": audit_section(tmp_path),
        }

    write(policy_file, policy(["c"]))
    write(tmp_path / "keys.yaml", keys_text((KEY_A, "team-a")))
    write(tmp_path / "system.json", config())
    srv = Server(tmp_path, env={"ROUTELLM_SYSTEM_CONFIG": str(tmp_path / "system.json")})
    try:
        named = {"X-Data-Class": "open", "X-RouteLLM-Fallbacks": "c"}
        assert srv.chat(KEY_A, **named) == (200, "hello from C")

        # A reload naming an unknown endpoint in the principal's list is rejected.
        write(policy_file, policy(["nosuch"]))
        srv.hup()
        (line,) = srv.wait_for(REJECTED)
        assert "principals.team-a.fallbacks" in line and "nosuch" in line
        assert srv.chat(KEY_A, **named) == (200, "hello from C")

        # A request held at `a`, then a reload that removes `c` and the permission.
        write(policy_file, policy(["c"]))
        gate = a.gate = threading.Event()
        held = {}
        worker = threading.Thread(target=lambda: held.update(out=srv.chat(KEY_A, **named)))
        worker.start()
        deadline = time.monotonic() + WAIT_DEADLINE
        while len(a.hits) < 3 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert len(a.hits) == 3

        write(policy_file, policy(False))
        write(tmp_path / "system.json", config(with_c=False))
        srv.hup()
        srv.wait_for(APPLIED)
        assert worker.is_alive(), "the held request ended before the reload"
        gate.set()
        worker.join(WAIT_DEADLINE)
        # Walked on: `a` failed, then `b`, then the fallback the old config allowed.
        assert held["out"] == (200, "hello from C")
        assert srv.chat(KEY_A, **named)[0] in (400, 403)
    finally:
        srv.stop()
