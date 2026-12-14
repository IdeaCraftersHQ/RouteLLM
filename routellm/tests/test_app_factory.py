"""The application factory and the command line that wraps it.

`create_app` builds the app from explicit settings, so one process can
build several; importing the module builds nothing and reads no flags.
`python -m routellm.openai_server` parses its flags into the same
settings, and `create_app_from_env` serves `uvicorn --factory`.
"""

import json
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]

_IMPORT_PROBE = """
import json, os, sys
sys.argv = ["x", "--no-such-flag"]
import routellm.openai_server as server
print(json.dumps({
    "has_app": hasattr(server, "app"),
    "controller": server.CONTROLLER is None,
    "tokenizers_env": "TOKENIZERS_PARALLELISM" in os.environ,
}))
"""


@pytest.mark.slow
def test_import_reads_no_flags_and_builds_nothing(tmp_path):
    """An argv the parser would reject does not stop the import."""
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )

    assert result.returncode == 0, result.stderr
    probe = json.loads(result.stdout.strip().splitlines()[-1])
    assert probe == {"has_app": False, "controller": True, "tokenizers_env": False}


@pytest.fixture
def server(monkeypatch, tmp_path):
    # Only the config a test hands over is read: no system, user or
    # environment layer from the machine the suite runs on.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROUTELLM_SYSTEM_CONFIG", str(tmp_path / "no-system.yaml"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("ROUTELLM_CONFIG", raising=False)
    import routellm.openai_server as module

    return module


@pytest.fixture
def gateway_config(tmp_path):
    """A config carrying two endpoints and a `default` tier over them."""
    config = tmp_path / "gateway.yaml"
    config.write_text(
        "endpoints:\n"
        "  big: {model: m_big}\n"
        "  small: {model: m_small}\n"
        "tiers:\n"
        "  default: {router: random, strong: big, weak: small}\n"
    )
    return str(config)


def _model_ids(app) -> list[str]:
    with TestClient(app) as client:
        return [m["id"] for m in client.get("/v1/models").json()["data"]]


def test_two_apps_in_one_process_keep_their_own_settings(server, gateway_config):
    first = server.create_app(config=gateway_config, routers=["random"], default_threshold=0.25)
    second = server.create_app(
        routers=["random"], default_threshold=0.75, strong_model="big", weak_model="small"
    )

    assert _model_ids(first) == ["default", "router-random-0.25"]
    assert _model_ids(second) == ["default", "router-random-0.75"]
    # Built second, served second: the first app still has its own.
    assert _model_ids(first) == ["default", "router-random-0.25"]


def test_factory_reads_the_config_it_is_given(server, gateway_config):
    app = server.create_app(server.ServerSettings(config=gateway_config, routers=["random"]))

    assert "default" in _model_ids(app)


@pytest.mark.parametrize(
    ("given", "missing"),
    [({"strong_model": "big"}, "--weak-model"), ({"weak_model": "small"}, "--strong-model")],
)
def test_factory_refuses_half_a_pair_naming_the_other(server, given, missing):
    with pytest.raises(ValueError, match="must be given together") as exc:
        server.create_app(**given)
    assert f"without {missing}" in str(exc.value)


# ---------------------------------------------------------------------------
# Something to route into
# ---------------------------------------------------------------------------


def test_factory_builds_an_app_with_nothing_to_route_into(server):
    """The factory loads nothing, so it cannot know yet: it never raises."""
    app = server.create_app()
    assert app.state.settings == server.ServerSettings()


def test_startup_refuses_nothing_to_route_into(server, tmp_path):
    """No `default` tier and no model flags: no model is assumed."""
    config = tmp_path / "no-default.yaml"
    config.write_text(
        "endpoints:\n"
        "  big: {model: m_big}\n"
        "  small: {model: m_small}\n"
        "tiers:\n"
        "  premium: {strong: big, weak: small}\n"
    )
    app = server.create_app(config=str(config), routers=["random"])

    with pytest.raises(ValueError, match="Nothing to route into") as exc:
        with TestClient(app):
            pass

    message = str(exc.value)
    assert "no 'default' tier" in message
    assert "under `tiers:`" in message
    assert "config.example.yaml" in message
    assert "--strong-model" in message and "--weak-model" in message
    # The config layers read are named, so the file that lacks the tier
    # can be found.
    assert str(config) in message


def test_startup_refuses_with_no_config_at_all(server):
    with pytest.raises(ValueError, match="Nothing to route into"):
        with TestClient(server.create_app(routers=["random"])):
            pass


def test_startup_with_a_default_tier_and_no_flags(server, gateway_config):
    app = server.create_app(config=gateway_config, routers=["random"])
    with TestClient(app) as client:
        ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
        assert server.CONTROLLER.default_model_pair is None
    assert ids == ["default", "router-random-0.5"]


def test_startup_with_both_flags_and_no_tier(server):
    app = server.create_app(routers=["random"], strong_model="big", weak_model="small")
    with TestClient(app) as client:
        ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
        pair = server.CONTROLLER.default_model_pair
    assert ids == ["default", "router-random-0.5"]
    assert (pair.strong, pair.weak) == ("big", "small")


def test_a_mounted_app_serves_once_its_parent_runs_its_lifespan(server, gateway_config):
    from contextlib import asynccontextmanager

    from fastapi import FastAPI

    gateway = server.create_app(config=gateway_config, default_threshold=0.2)

    @asynccontextmanager
    async def lifespan(_app):
        async with gateway.router.lifespan_context(gateway):
            yield

    parent = FastAPI(lifespan=lifespan)
    parent.mount("/llm", gateway)

    with TestClient(parent) as client:
        ids = [m["id"] for m in client.get("/llm/v1/models").json()["data"]]
    assert ids == ["default", "router-random-0.2"]


def test_health_answers(server, gateway_config):
    with TestClient(server.create_app(config=gateway_config)) as client:
        body = client.get("/health").json()
    assert body["status"] == "online"
    assert set(body["config"]) == {"digest", "reloads", "last_reload"}


def test_adapter_routes_are_mounted_on_every_app(server):
    app = server.create_app()
    assert app.url_path_for("create_chat_completion") == "/v1/chat/completions"
    assert "/v1/messages" in {getattr(r, "path", None) for r in app.routes}


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


@pytest.fixture
def launched(server, monkeypatch):
    """Run `main` with `uvicorn.run` captured instead of serving."""
    calls = []
    monkeypatch.setattr(server.uvicorn, "run", lambda app, **kw: calls.append((app, kw)))
    # Set first so the variable `main` exports is undone after the test.
    monkeypatch.setenv(server.SERVER_ARGS_ENV, "")
    monkeypatch.delenv(server.SERVER_ARGS_ENV)
    return calls


def test_cli_hands_its_flags_to_the_factory(server, launched, gateway_config):
    server.main(
        [
            "--config",
            gateway_config,
            "--routers",
            "random",
            "--default-threshold",
            "0.4",
            "--host",
            "0.0.0.0",
            "--port",
            "7070",
            "--no-user-config",
        ]
    )

    ((app, kw),) = launched
    assert kw["host"] == "0.0.0.0"
    assert kw["port"] == 7070
    settings = app.state.settings
    assert settings.host == "0.0.0.0"
    assert settings.default_threshold == 0.4
    assert settings.no_user_config is True
    assert _model_ids(app) == ["default", "router-random-0.4"]


def test_cli_rejects_half_a_pair(server, launched, capsys):
    with pytest.raises(SystemExit) as exc:
        server.main(["--strong-model", "big"])
    assert exc.value.code == 2
    assert launched == []
    assert "--strong-model was given without --weak-model" in capsys.readouterr().err


def test_cli_workers_start_the_env_factory_with_the_same_flags(server, launched, monkeypatch):
    argv = ["--routers", "random", "--default-threshold", "0.6", "--workers", "2"]
    server.main(argv)

    ((target, kw),) = launched
    assert target == "routellm.openai_server:create_app_from_env"
    assert kw["factory"] is True
    assert kw["workers"] == 2
    assert kw["timeout_worker_healthcheck"] == server.WORKER_HEALTHCHECK_TIMEOUT == 30
    # A worker process sees the environment main left behind.
    app = server.create_app_from_env()
    assert app.state.settings.default_threshold == 0.6


def test_cli_workers_pass_the_healthcheck_timeout_to_the_supervisor(server, launched):
    server.main(["--routers", "random", "--workers", "2", "--timeout-worker-healthcheck", "90"])

    ((_, kw),) = launched
    assert kw["timeout_worker_healthcheck"] == 90
    # The flag concerns the supervisor only; a worker parses it and builds the same app.
    assert server.create_app_from_env().state.settings == server.ServerSettings(routers=["random"])


def test_env_factory_without_flags_uses_the_defaults(server, monkeypatch):
    monkeypatch.delenv(server.SERVER_ARGS_ENV, raising=False)
    assert server.create_app_from_env().state.settings == server.ServerSettings()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _get(url: str):
    with urllib.request.urlopen(url, timeout=2) as response:
        return json.loads(response.read())


@pytest.mark.slow
def test_uvicorn_factory_serves_from_the_environment(tmp_path):
    port = _free_port()
    env = {
        "PYTHONPATH": str(REPO_ROOT),
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "ROUTELLM_SYSTEM_CONFIG": str(tmp_path / "none.yaml"),
        "ROUTELLM_SERVER_ARGS": "--routers random --default-threshold 0.3 "
        "--strong-model big --weak-model small",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "--factory",
            "routellm.openai_server:create_app_from_env",
            "--port",
            str(port),
        ],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while True:
            try:
                health = _get(f"{base}/health")
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    proc.kill()
                    pytest.fail(proc.stdout.read())
                time.sleep(0.02)
        assert health["status"] == "online"
        models = [m["id"] for m in _get(f"{base}/v1/models")["data"]]
        assert models == ["default", "router-random-0.3"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _cli_env(tmp_path) -> dict[str, str]:
    return {
        "PYTHONPATH": str(REPO_ROOT),
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "ROUTELLM_SYSTEM_CONFIG": str(tmp_path / "none.yaml"),
    }


@pytest.mark.slow
@pytest.mark.parametrize("workers", ["0", "2"])
def test_cli_exits_non_zero_when_startup_fails(tmp_path, workers):
    """A config the lifespan rejects is a failed start, with or without workers.

    A supervisor (systemd, a container runtime) reads the exit status; a
    clean exit after a failed start would hide the failure.
    """
    config = tmp_path / "bad.yaml"
    config.write_text('endpoints:\n  big: {model: ""}\n')
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "routellm.openai_server",
            "--config",
            str(config),
            "--port",
            str(_free_port()),
            "--workers",
            workers,
        ],
        cwd=tmp_path,
        env=_cli_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert "Endpoint model must be a non-empty string" in result.stderr
    assert result.returncode == 3, result.stderr


@pytest.mark.slow
def test_cli_workers_exit_zero_when_stopped_after_a_clean_start(tmp_path, gateway_config):
    """SIGTERM after a successful start is a clean stop, not a failure."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "routellm.openai_server",
            "--config",
            gateway_config,
            "--routers",
            "random",
            "--port",
            str(port),
            "--workers",
            "2",
        ],
        cwd=tmp_path,
        env=_cli_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                assert _get(f"http://127.0.0.1:{port}/health")["status"] == "online"
                break
            except OSError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    proc.kill()
                    pytest.fail(proc.stdout.read())
                time.sleep(0.02)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=30) == 0, proc.stdout.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
