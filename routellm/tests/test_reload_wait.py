"""`routellm-reload --wait`: signal, then read `/health` until the reload is counted.

The server is a stand-in process on the loopback interface: it answers
`/health` like the real one (the `config` block only to a known key
when it is given one) and, on SIGHUP, counts a reload with the result
named in its mode file. Nothing else is contacted.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

from routellm import reload_cli, reload_wait
from routellm.tests.http_server import FakeHTTPServer

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform"),
]

DEADLINE = 15.0
KEY = "sk-wait-" + "5eed1e"

SERVER = textwrap.dedent(
    """
    import json, signal, sys, threading, time
    from http.server import BaseHTTPRequestHandler

    from routellm.tests.http_server import FakeHTTPServer

    port, mode_file, key = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    counts = {"applied": 0, "rejected": 0, "restart_required": 0}

    def hup(*_):
        mode = open(mode_file).read().strip()
        if mode in counts:
            def later():
                time.sleep(0.3)
                counts[mode] += 1
            threading.Thread(target=later, daemon=True).start()

    signal.signal(signal.SIGHUP, hup)

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            body = {"status": "online"}
            if key == "-" or self.headers.get("authorization") == "Bearer " + key:
                body["config"] = {"digest": "d", "reloads": dict(counts), "last_reload": None}
            data = json.dumps(body).encode()
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    httpd = FakeHTTPServer(("127.0.0.1", port), Health)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    while True:
        time.sleep(0.05)
    """
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StandInServer:
    def __init__(self, tmp_path: Path, mode: str, key: str = "-"):
        self.port = free_port()
        self.mode = tmp_path / "mode"
        self.mode.write_text(mode)
        script = tmp_path / "stand_in_server.py"
        script.write_text(SERVER)
        self.proc = subprocess.Popen(
            [
                sys.executable,
                str(script),
                str(self.port),
                str(self.mode),
                key,
                "routellm.openai_server",
                "--host",
                "0.0.0.0",
                "--port",
                str(self.port),
            ],
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
        )
        self.pid = self.proc.pid
        end = time.monotonic() + DEADLINE
        while time.monotonic() < end:
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.2).close()
                return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("the stand-in server did not start")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(DEADLINE)


@pytest.fixture
def servers(tmp_path):
    started = []

    def start(mode="applied", key="-"):
        srv = StandInServer(tmp_path, mode, key)
        started.append(srv)
        return srv

    yield start
    for srv in started:
        srv.stop()


def run(capsys, *argv: str) -> tuple[int, str]:
    code = reload_cli.main(list(argv))
    out = capsys.readouterr()
    text = out.out + out.err
    assert KEY not in text
    return code, text


@pytest.mark.parametrize(
    ("mode", "code", "says"),
    [
        ("applied", reload_cli.EXIT_OK, "applied"),
        ("rejected", reload_cli.EXIT_REJECTED, "rejected"),
        ("restart_required", reload_cli.EXIT_RESTART_REQUIRED, "restart"),
    ],
)
def test_wait_reports_how_the_reload_ended(capsys, servers, mode, code, says):
    srv = servers(mode)
    # No --url: the address comes from the server's --host/--port.
    got, text = run(capsys, "--pid", str(srv.pid), "--no-lint", "--wait")
    assert got == code
    assert says in text


def test_wait_gives_up_after_its_timeout(capsys, servers):
    srv = servers("none")
    started = time.monotonic()
    got, text = run(capsys, "--pid", str(srv.pid), "--no-lint", "--wait", "--wait-timeout", "1")
    assert got == reload_cli.EXIT_WAIT_TIMEOUT
    assert "timed out" in text
    assert time.monotonic() - started < 10


def test_an_explicit_url_is_used(capsys, servers):
    srv = servers()
    url = f"http://127.0.0.1:{srv.port}"
    got, _ = run(capsys, "--pid", str(srv.pid), "--no-lint", "--wait", "--url", url)
    assert got == reload_cli.EXIT_OK


def test_with_auth_the_key_comes_from_the_named_variable(capsys, servers, monkeypatch):
    srv = servers(key=KEY)
    monkeypatch.setenv("RELOAD_KEY", KEY)
    got, _ = run(capsys, "--pid", str(srv.pid), "--no-lint", "--wait", "--key-env", "RELOAD_KEY")
    assert got == reload_cli.EXIT_OK


def test_without_the_status_nothing_is_sent(capsys, servers, tmp_path):
    srv = servers(key=KEY)  # no key given: /health shows liveness only
    got, text = run(capsys, "--pid", str(srv.pid), "--no-lint", "--wait")
    assert got == reload_cli.EXIT_NO_STATUS
    assert "--key-env" in text
    time.sleep(0.6)
    status = json.loads(
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, urllib.request; print(urllib.request.urlopen(urllib.request."
                "Request(sys.argv[1], headers={'authorization': 'Bearer ' + sys.argv[2]})).read()"
                ".decode())",
                f"http://127.0.0.1:{srv.port}/health",
                KEY,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    assert status["config"]["reloads"]["applied"] == 0


def test_a_key_variable_that_is_not_set_is_a_usage_error(capsys, servers, monkeypatch):
    srv = servers(key=KEY)
    monkeypatch.delenv("RELOAD_KEY", raising=False)
    got, text = run(capsys, "--pid", str(srv.pid), "--no-lint", "--wait", "--key-env", "RELOAD_KEY")
    assert got == reload_cli.EXIT_USAGE
    assert "RELOAD_KEY" in text


def test_wait_with_workers_is_refused(capsys):
    with pytest.raises(SystemExit) as stop:
        reload_cli.main(["--pid", str(os.getpid()), "--no-lint", "--wait", "--workers"])
    assert stop.value.code == reload_cli.EXIT_USAGE
    assert "per worker" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "url"),
    [
        (["python", "-m", "routellm.openai_server"], "http://127.0.0.1:6060"),
        (["python", "-m", "routellm.openai_server", "--port", "7000"], "http://127.0.0.1:7000"),
        (["x", "--host=10.0.0.5", "--port=7001"], "http://10.0.0.5:7001"),
        (["x", "--host", "0.0.0.0", "--port", "7002"], "http://127.0.0.1:7002"),
        (["x", "--host", "::", "--port", "7003"], "http://[::1]:7003"),
        (["x", "--host", "::1", "--port", "7004"], "http://[::1]:7004"),
        (
            ["python", "-m", "uvicorn", "--factory", "routellm.openai_server:create_app_from_env"],
            "http://127.0.0.1:8000",
        ),
        (["uvicorn", "app:make", "--host", "0.0.0.0"], "http://127.0.0.1:8000"),
    ],
)
def test_the_address_comes_from_the_command_line(argv, url):
    assert reload_cli.health_url(argv) == url


def test_an_unknown_server_without_a_port_needs_a_url():
    with pytest.raises(reload_wait.NoStatus, match="--url"):
        reload_cli.health_url(["python", "serve.py"])


@pytest.mark.parametrize("flag", [["--url", "http://127.0.0.1:1"], ["--key-env", "RELOAD_KEY"]])
def test_wait_options_without_wait_are_refused(capsys, flag):
    with pytest.raises(SystemExit) as stop:
        reload_cli.main(["--pid", str(os.getpid()), "--no-lint", *flag])
    assert stop.value.code == reload_cli.EXIT_USAGE
    assert "--wait" in capsys.readouterr().err


# --- what /health answers ---------------------------------------------------


class Answers:
    """In-process /health stand-ins: a redirect, odd bodies; records what each got."""

    def __init__(self):
        self.seen: list[tuple[str, str | None]] = []
        target = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                target.seen.append((self.path, self.headers.get("authorization")))
                kind = self.path.split("/")[1]
                if kind == "redirect":
                    self.send_response(302)
                    self.send_header("location", f"http://localhost:{target.port}/ok/health")
                    self.end_headers()
                    return
                body = {
                    "ok": {"status": "online", "config": {"reloads": {"applied": 0}}},
                    "odd": {"status": "online", "config": "x"},
                    "huge": {
                        "status": "online",
                        "config": {"reloads": {"applied": 0}},
                        "pad": "x" * (reload_wait.MAX_BODY + 10),
                    },
                }[kind]
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = FakeHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def url(self, kind: str) -> str:
        return f"http://127.0.0.1:{self.port}/{kind}"


@pytest.fixture
def answers():
    a = Answers()
    yield a
    a.server.shutdown()
    a.server.server_close()


def test_a_redirect_is_refused_and_the_key_goes_nowhere_else(answers):
    with pytest.raises(reload_wait.NoStatus, match="redirect"):
        reload_wait.read_reloads(answers.url("redirect"), KEY)
    assert answers.seen == [("/redirect/health", f"Bearer {KEY}")]


def test_a_redirect_means_nothing_is_sent(capsys, servers, answers):
    srv = servers()
    got, text = run(
        capsys, "--pid", str(srv.pid), "--no-lint", "--wait", "--url", answers.url("redirect")
    )
    assert got == reload_cli.EXIT_NO_STATUS
    assert "redirect" in text
    time.sleep(0.6)
    assert reload_wait.read_reloads(f"http://127.0.0.1:{srv.port}", None)["applied"] == 0


@pytest.mark.parametrize("kind", ["odd", "huge"])
def test_an_answer_that_is_not_a_record_is_unreadable(answers, kind):
    with pytest.raises(reload_wait.NoStatus):
        reload_wait.read_reloads(answers.url(kind), None)


def test_a_record_is_read(answers):
    assert reload_wait.read_reloads(answers.url("ok"), None) == {"applied": 0}
