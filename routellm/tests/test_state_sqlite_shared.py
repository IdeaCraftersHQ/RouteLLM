"""The `sqlite` state backend shared between processes, and in the app.

Each worker is a separate Python process that opens the same file
through the gateway's own store (`routellm.state.kit.SqliteStore`, or
the app's `app.state.state_store`), never through kit directly, and
waits for a start file so the processes race. Needs the `state` extra.
"""

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.needs("state")

REPO = Path(__file__).resolve().parents[2]

#: Prepended to every worker: open the store, wait for the start file.
PRELUDE = """
import asyncio, json, os, sys, time
from pathlib import Path
from routellm.state.kit import SqliteStore

DB, GO = Path(sys.argv[1]), Path(sys.argv[2])
ARGS = json.loads(sys.argv[3])


async def main():
    store = SqliteStore(DB, busy_timeout_ms=10_000)
    while not GO.exists():
        await asyncio.sleep(0.002)
    out = await work(store, **ARGS)
    await store.close()
    print(json.dumps(out))
"""

INCR = """
async def work(store, n):
    for _ in range(n):
        await store.incr("count", 1)
    return None
"""

BOUNDED = """
async def work(store, n, ceiling):
    return [ok for _ in range(n) for _, ok in [await store.incr("budget", 1, ceiling=ceiling)]]
"""

CAS = """
async def work(store, me):
    return await store.cas("lease", None, me.encode())
"""

PUT_TTL = """
async def work(store, ttl):
    await store.put("short", b"lived", ttl_s=ttl)
    return await store.get("short") == b"lived"
"""


def _env(tmp_path):
    return {
        **os.environ,
        "PYTHONPATH": str(REPO),
        "HOME": str(tmp_path),
    }


def race(tmp_path, body, args_per_proc, timeout=120):
    """Start one process per `args_per_proc` entry on one file; their parsed outputs."""
    db, go = tmp_path / "state" / "shared.db", tmp_path / "go"
    db.parent.mkdir(mode=0o700, exist_ok=True)
    code = PRELUDE + body + "\nasyncio.run(main())\n"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(db), str(go), json.dumps(args)],
            cwd=REPO,
            env=_env(tmp_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for args in args_per_proc
    ]
    time.sleep(0.5)  # let every process import and open the file
    go.touch()
    outs = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=timeout)
        assert proc.returncode == 0, stderr
        outs.append(json.loads(stdout.strip().splitlines()[-1]))
    return db, outs


def _read(db, key):
    import asyncio

    from routellm.state.kit import SqliteStore

    async def run():
        store = SqliteStore(db)
        try:
            return await store.get(key)
        finally:
            await store.close()

    return asyncio.run(run())


# -- across processes ---------------------------------------------------------------


@pytest.mark.slow
def test_increments_from_several_processes_land_exactly(tmp_path):
    procs, each = 4, 250
    db, _ = race(tmp_path, INCR, [{"n": each}] * procs)
    assert _read(db, "count") == b"%d" % (procs * each)


@pytest.mark.slow
def test_a_bounded_race_across_processes_accepts_exactly_the_ceiling(tmp_path):
    db, outs = race(tmp_path, BOUNDED, [{"n": 100, "ceiling": 150}] * 4)
    assert sum(ok for out in outs for ok in out) == 150
    assert _read(db, "budget") == b"150"


@pytest.mark.slow
def test_of_several_processes_racing_one_cas_exactly_one_wins(tmp_path):
    db, outs = race(tmp_path, CAS, [{"me": f"p{i}"} for i in range(6)])
    assert outs.count(True) == 1
    assert _read(db, "lease") == f"p{outs.index(True)}".encode()


@pytest.mark.slow
def test_a_ttl_set_in_one_process_expires_in_another(tmp_path):
    db, outs = race(tmp_path, PUT_TTL, [{"ttl": 0.5}])
    assert outs == [True]
    assert _read(db, "short") == b"lived"
    time.sleep(0.7)
    assert _read(db, "short") is None


# -- the app -------------------------------------------------------------------------

ROUTABLE = (
    "endpoints:\n"
    "  big: {model: m_big}\n"
    "  small: {model: m_small}\n"
    "tiers:\n"
    "  default: {router: random, strong: big, weak: small}\n"
)


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    import routellm.openai_server as module

    return module


def _serve(server, tmp_path, config_text, **settings):
    config = tmp_path / "gateway.yaml"
    config.write_text(ROUTABLE + config_text)
    return server.create_app(
        server.ServerSettings(config=str(config), routers=["random"], **settings)
    )


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_the_app_starts_on_sqlite_with_an_owner_only_file(server, tmp_path):
    import asyncio

    app = _serve(server, tmp_path, "state:\n  backend: sqlite\n  path: data/state.db\n")
    db = tmp_path / "data" / "state.db"
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        store = app.state.state_store
        assert (store.backend, store.atomic) == ("sqlite", True)
        asyncio.run(store.put("probe", b"x"))
        assert asyncio.run(store.get("probe")) == b"x"
        assert _mode(db.parent) == 0o700
        # The write-ahead log and its index take the database file's mode.
        for path in (db, db.with_name("state.db-wal"), db.with_name("state.db-shm")):
            assert _mode(path) == 0o600, path
    assert store.closed


def test_the_app_accepts_money_and_privacy_state_on_sqlite(server, tmp_path):
    app = _serve(
        server,
        tmp_path,
        "state:\n  backend: sqlite\n  path: data/state.db\n",
        payment_budget="$1.00",
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert app.state.state_store.atomic is True


APP_WORKER = """
import asyncio, sys, time
from pathlib import Path
from fastapi.testclient import TestClient
import routellm.openai_server as server
from routellm.state.base import StateUnavailable

config, me, other = sys.argv[1], sys.argv[2], sys.argv[3]
app = server.create_app(server.ServerSettings(config=config, routers=["random"]))
with TestClient(app) as client:
    assert client.get("/health").status_code == 200
    store = app.state.state_store
    deadline = time.monotonic() + 30
    # A call that finds the file locked by the other process fails inside
    # the store's timeout, as any state call may; a holder would try again.
    written, seen = False, None
    while (not written or seen is None) and time.monotonic() < deadline:
        try:
            if not written:
                asyncio.run(store.put("hello/" + me, me.encode()))
                written = True
            seen = asyncio.run(store.get("hello/" + other))
        except StateUnavailable:
            pass
        time.sleep(0.02)
    print("SEEN", seen.decode() if seen else None)
"""


@pytest.mark.slow
def test_two_app_processes_on_one_file_see_each_others_writes(tmp_path):
    config = tmp_path / "gateway.yaml"
    config.write_text(ROUTABLE + "state:\n  backend: sqlite\n  path: data/state.db\n")
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", APP_WORKER, str(config), me, other],
            cwd=tmp_path,
            env=_env(tmp_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for me, other in (("a", "b"), ("b", "a"))
    ]
    seen = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=120)
        assert proc.returncode == 0, stderr
        seen.append(stdout.strip().splitlines()[-1])
    assert seen == ["SEEN b", "SEEN a"]
