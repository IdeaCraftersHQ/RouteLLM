"""`routellm-reload`: lint the config, then SIGHUP the running server.

Every process signalled here is one the test started: a small Python
stand-in that records each SIGHUP it receives in a file. The lint is a
command the test names, and the launchd lookup goes through a fake
`launchctl` first on `PATH`. No real server, service manager or
network is involved.
"""

import os
import shlex
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from routellm import reload_cli

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform"),
]

DEADLINE = 15.0
#: Carried on a stand-in's command line; must never be printed.
SECRET_ARG = "--fake-credential=do-not-print-" + "f3a9c1"

STAND_IN = textwrap.dedent(
    """
    import os, signal, subprocess, sys, time
    log, workers, tracker = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
    name = os.environ.get("STAND_IN_NAME", "server")

    def note(text):
        with open(log, "a") as f:
            f.write(text + "\\n")

    def child(child_name, *marks):
        return subprocess.Popen(
            [sys.executable, __file__, log, "0", "0", *marks],
            env={**os.environ, "STAND_IN_NAME": child_name},
        )

    signal.signal(signal.SIGHUP, lambda *_: note(name + " hup"))
    # As uvicorn's --workers parent has them: spawned workers, and
    # multiprocessing's resource tracker, which SIGHUP would end.
    kids = [child(f"worker{i}", "spawn_main", "--multiprocessing-fork") for i in range(workers)]
    if tracker:
        kids.append(child("tracker", "multiprocessing.resource_tracker"))
    signal.signal(signal.SIGTERM, lambda *_: ([k.terminate() for k in kids], sys.exit(0)))
    note(name + " ready")
    while True:
        time.sleep(0.05)
    """
)


def wait_for(check, what: str):
    end = time.monotonic() + DEADLINE
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


class StandIn:
    """A process that logs each SIGHUP; `marker` goes on its command line."""

    def __init__(self, tmp_path: Path, marker: str, workers: int = 0, tracker: bool = False):
        script = tmp_path / "stand_in.py"
        script.write_text(STAND_IN)
        # Named apart from `marker`, so that only the parent carries it.
        self.log = tmp_path / f"stand_in_{len(list(tmp_path.glob('stand_in_*.log')))}.log"
        argv = [str(self.log), str(workers), "1" if tracker else "0", marker, SECRET_ARG]
        self.proc = subprocess.Popen(
            [sys.executable, str(script), *argv],
            env={"PATH": os.environ["PATH"], "HOME": str(tmp_path)},
        )
        self.pid = self.proc.pid
        want = 1 + workers + int(tracker)
        wait_for(lambda: len(self.lines("ready")) == want, f"{marker} to start")

    def lines(self, word: str) -> list[str]:
        text = self.log.read_text() if self.log.exists() else ""
        return [ln for ln in text.splitlines() if word in ln]

    def hups(self) -> list[str]:
        return [ln.split()[0] for ln in self.lines("hup")]

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(DEADLINE)


@pytest.fixture
def stand_ins(tmp_path):
    started = []

    def start(marker="routellm.openai_server", workers=0, tracker=False):
        proc = StandIn(tmp_path, marker, workers, tracker)
        started.append(proc)
        return proc

    yield start
    for proc in started:
        proc.stop()


def py(code: str) -> str:
    """A lint command: this interpreter running `code`."""
    return shlex.join([sys.executable, "-c", code])


def lint_ok(note: Path) -> str:
    return py(f"open({str(note)!r}, 'a').write('lint\\n')")


LINT_FAILS = py(f"import sys; print('LINT FAIL'); sys.exit(1)  # {SECRET_ARG}")


def run(capsys, *argv: str) -> tuple[int, str]:
    code = reload_cli.main(list(argv))
    out = capsys.readouterr()
    text = out.out + out.err
    assert SECRET_ARG not in text
    return code, text


def settle():
    """Long enough for a signal that was sent to have been logged."""
    time.sleep(0.3)


# --- the happy path -------------------------------------------------------


def test_lint_runs_first_then_the_server_gets_one_sighup(capsys, stand_ins, tmp_path):
    srv = stand_ins()
    order = tmp_path / "order.log"
    code, text = run(capsys, "--pid", str(srv.pid), "--lint", lint_ok(order))
    assert code == reload_cli.EXIT_OK
    wait_for(lambda: srv.hups() == ["server"], "the SIGHUP")
    assert order.read_text() == "lint\n"
    assert f"pid {srv.pid}" in text
    settle()
    assert srv.hups() == ["server"]
    assert srv.proc.poll() is None


def test_every_lint_command_must_pass(capsys, stand_ins, tmp_path):
    srv = stand_ins()
    order = tmp_path / "order.log"
    code, _ = run(capsys, "--pid", str(srv.pid), "--lint", lint_ok(order), "--lint", lint_ok(order))
    assert code == reload_cli.EXIT_OK
    assert order.read_text() == "lint\nlint\n"
    wait_for(lambda: srv.hups() == ["server"], "the SIGHUP")


def test_dry_run_lints_and_finds_the_server_but_sends_nothing(capsys, stand_ins, tmp_path):
    srv = stand_ins()
    order = tmp_path / "order.log"
    code, text = run(capsys, "--pid", str(srv.pid), "--lint", lint_ok(order), "--dry-run")
    assert code == reload_cli.EXIT_OK
    assert order.read_text() == "lint\n"
    assert str(srv.pid) in text
    settle()
    assert srv.hups() == []


def test_no_lint_must_be_asked_for(capsys, stand_ins):
    srv = stand_ins()
    with pytest.raises(SystemExit) as stop:
        reload_cli.main(["--pid", str(srv.pid)])
    assert stop.value.code == reload_cli.EXIT_USAGE
    code, _ = run(capsys, "--pid", str(srv.pid), "--no-lint")
    assert code == reload_cli.EXIT_OK
    wait_for(lambda: srv.hups() == ["server"], "the SIGHUP")


# --- the lint fails -------------------------------------------------------


def test_a_failing_lint_sends_nothing_and_says_so(capsys, stand_ins):
    srv = stand_ins()
    code, text = run(capsys, "--pid", str(srv.pid), "--lint", LINT_FAILS)
    assert code == reload_cli.EXIT_LINT
    assert "lint failed" in text and "not reloading" in text
    settle()
    assert srv.hups() == []


def test_a_lint_that_cannot_run_sends_nothing(capsys, stand_ins, tmp_path):
    srv = stand_ins()
    code, text = run(capsys, "--pid", str(srv.pid), "--lint", str(tmp_path / "no-such-lint"))
    assert code == reload_cli.EXIT_LINT
    assert "could not run" in text
    settle()
    assert srv.hups() == []


# --- finding the server ---------------------------------------------------


def test_a_pidfile_names_the_server(capsys, stand_ins, tmp_path):
    srv = stand_ins()
    pidfile = tmp_path / "server.pid"
    pidfile.write_text(f"{srv.pid}\n")
    code, _ = run(capsys, "--pidfile", str(pidfile), "--no-lint")
    assert code == reload_cli.EXIT_OK
    wait_for(lambda: srv.hups() == ["server"], "the SIGHUP")


def exited_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


@pytest.mark.parametrize("content", [None, "", "not-a-pid\n", "-4\n", "stale"])
def test_no_server_behind_the_pidfile_is_reported_before_any_lint(capsys, tmp_path, content):
    pidfile = tmp_path / "server.pid"
    if content == "stale":
        content = f"{exited_pid()}\n"
    if content is not None:
        pidfile.write_text(content)
    order = tmp_path / "order.log"
    code, text = run(capsys, "--pidfile", str(pidfile), "--lint", lint_ok(order))
    assert code == reload_cli.EXIT_NO_SERVER
    assert "no server" in text
    assert not order.exists()


def test_a_pid_that_is_not_a_routellm_process_is_refused(capsys, stand_ins):
    other = stand_ins("unrelated-stand-in")
    code, text = run(capsys, "--pid", str(other.pid), "--no-lint")
    assert code == reload_cli.EXIT_NO_SERVER
    assert "not a routellm server" in text
    settle()
    assert other.hups() == []


def test_expect_names_what_the_command_line_must_contain(capsys, stand_ins):
    other = stand_ins("unrelated-stand-in")
    code, _ = run(capsys, "--pid", str(other.pid), "--no-lint", "--expect", "unrelated-stand")
    assert code == reload_cli.EXIT_OK
    wait_for(lambda: other.hups() == ["server"], "the SIGHUP")


def fake_launchctl(tmp_path: Path, monkeypatch, body: str):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    tool = bin_dir / "launchctl"
    tool.write_text(f"#!/bin/sh\n{body}\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def plist(label: str, pid: int | None) -> str:
    pid_line = f'\\t"PID" = {pid};\\n' if pid is not None else ""
    return (
        f'[ "$1" = list ] && [ "$2" = {label} ] || '
        '{ echo "Could not find service" >&2; exit 113; }\n'
        f'printf \'{{\\n\\t"Label" = "{label}";\\n{pid_line}\\t"LastExitStatus" = 0;\\n}};\\n\''
    )


def test_a_launchd_label_names_the_server(capsys, stand_ins, tmp_path, monkeypatch):
    srv = stand_ins()
    fake_launchctl(tmp_path, monkeypatch, plist("local.routellm", srv.pid))
    code, _ = run(capsys, "--launchd", "local.routellm", "--no-lint")
    assert code == reload_cli.EXIT_OK
    wait_for(lambda: srv.hups() == ["server"], "the SIGHUP")


def test_a_launchd_job_not_loaded_or_not_running_is_no_server(capsys, tmp_path, monkeypatch):
    fake_launchctl(tmp_path, monkeypatch, plist("local.routellm", None))
    code, text = run(capsys, "--launchd", "local.routellm", "--no-lint")
    assert code == reload_cli.EXIT_NO_SERVER
    assert "not running" in text

    code, text = run(capsys, "--launchd", "other.label", "--no-lint")
    assert code == reload_cli.EXIT_NO_SERVER
    assert "not loaded" in text


def test_exactly_one_way_to_find_the_server(stand_ins, tmp_path):
    with pytest.raises(SystemExit) as stop:
        reload_cli.main(["--no-lint"])
    assert stop.value.code == reload_cli.EXIT_USAGE
    with pytest.raises(SystemExit) as stop:
        reload_cli.main(["--pid", "1", "--pidfile", str(tmp_path / "p"), "--no-lint"])
    assert stop.value.code == reload_cli.EXIT_USAGE


# --- workers ---------------------------------------------------------------


def test_workers_signals_each_worker_and_never_the_parent_or_the_tracker(capsys, stand_ins):
    srv = stand_ins(workers=2, tracker=True)
    code, _ = run(capsys, "--pid", str(srv.pid), "--no-lint", "--workers")
    assert code == reload_cli.EXIT_OK
    wait_for(lambda: sorted(srv.hups()) == ["worker0", "worker1"], "both workers' SIGHUP")
    settle()
    assert sorted(srv.hups()) == ["worker0", "worker1"]


def test_workers_without_any_worker_is_no_server(capsys, stand_ins):
    srv = stand_ins(tracker=True)
    code, text = run(capsys, "--pid", str(srv.pid), "--no-lint", "--workers")
    assert code == reload_cli.EXIT_NO_SERVER
    assert "no worker" in text
    settle()
    assert srv.hups() == []


def test_a_workers_parent_is_refused_without_workers(capsys, stand_ins):
    srv = stand_ins(workers=2, tracker=True)
    code, text = run(capsys, "--pid", str(srv.pid), "--no-lint")
    assert code == reload_cli.EXIT_USAGE
    assert "--workers" in text
    settle()
    assert srv.hups() == []


# --- the server checked again after the lint -------------------------------


def test_a_server_gone_during_the_lint_is_not_signalled(capsys, stand_ins, tmp_path):
    srv = stand_ins()
    pidfile = tmp_path / "server.pid"
    pidfile.write_text(f"{srv.pid}\n")
    stale = exited_pid()
    # The lint rewrites the pidfile, as a restart in the meantime would.
    moved = py(f"open({str(pidfile)!r}, 'w').write('{stale}\\n')")
    code, text = run(capsys, "--pidfile", str(pidfile), "--lint", moved)
    assert code == reload_cli.EXIT_NO_SERVER
    assert "no server" in text
    settle()
    assert srv.hups() == []


def test_a_lint_that_runs_too_long_is_stopped_and_sends_nothing(capsys, stand_ins):
    srv = stand_ins()
    slow = py("import time; time.sleep(30)")
    started = time.monotonic()
    code, text = run(capsys, "--pid", str(srv.pid), "--lint", slow, "--lint-timeout", "0.5")
    assert time.monotonic() - started < 15
    assert code == reload_cli.EXIT_LINT
    assert "timed out" in text
    settle()
    assert srv.hups() == []


# --- without ps and pgrep ---------------------------------------------------


def fake_proc(tmp_path: Path, monkeypatch, processes: dict[int, list[str]], children: dict) -> None:
    """A /proc tree with `processes` (pid: argv) and `children` (pid: [pid...])."""
    root = tmp_path / "proc"
    (root / "self").mkdir(parents=True)
    (root / "self" / "cmdline").write_bytes(b"python\0")
    for pid, argv in processes.items():
        task = root / str(pid) / "task" / str(pid)
        task.mkdir(parents=True)
        (root / str(pid) / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")
        (task / "children").write_text(" ".join(str(c) for c in children.get(pid, [])))
    monkeypatch.setattr(reload_cli, "PROC", root)
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))


SERVER_ARGV = ["python", "-m", "routellm.openai_server", "--workers", "2"]
WORKER_ARGV = [
    "python",
    "-c",
    "from multiprocessing.spawn import spawn_main",
    "--multiprocessing-fork",
]
TRACKER_ARGV = ["python", "-c", "from multiprocessing.resource_tracker import main;main(7)"]


def test_proc_is_read_where_there_is_one(capsys, tmp_path, monkeypatch):
    fake_proc(
        tmp_path,
        monkeypatch,
        {4242: SERVER_ARGV, 4243: WORKER_ARGV, 4244: TRACKER_ARGV, 4245: WORKER_ARGV},
        {4242: [4243, 4244, 4245]},
    )
    code, text = run(capsys, "--pid", "4242", "--no-lint", "--workers", "--dry-run")
    assert code == reload_cli.EXIT_OK
    assert "pid 4243, 4245" in text
    code, text = run(capsys, "--pid", "4242", "--no-lint", "--dry-run")
    assert code == reload_cli.EXIT_USAGE
    code, text = run(capsys, "--pid", "4999", "--no-lint", "--dry-run")
    assert code == reload_cli.EXIT_NO_SERVER


def test_proc_without_children_files_falls_back_to_pgrep(capsys, tmp_path, monkeypatch):
    fake_proc(tmp_path, monkeypatch, {4242: SERVER_ARGV, 4243: WORKER_ARGV}, {})
    task = tmp_path / "proc" / "4242" / "task" / "4242"
    (task / "children").unlink()
    (tmp_path / "proc" / "4242" / "task" / "4299").mkdir()
    (tmp_path / "proc" / "4242" / "task" / "4299" / "children").mkdir()  # unreadable
    pgrep = tmp_path / "empty-bin" / "pgrep"
    pgrep.write_text('#!/bin/sh\n[ "$1" = -P ] && [ "$2" = 4242 ] && echo 4243\n')
    pgrep.chmod(0o755)
    code, text = run(capsys, "--pid", "4242", "--no-lint", "--workers", "--dry-run")
    assert code == reload_cli.EXIT_OK
    assert "pid 4243" in text


def test_no_ps_and_no_proc_is_its_own_exit_status(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(reload_cli, "PROC", tmp_path / "no-proc")
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    code, text = run(capsys, "--pid", str(os.getpid()), "--no-lint", "--dry-run")
    assert code == reload_cli.EXIT_INSPECT
    assert "ps" in text and "Traceback" not in text


def test_a_ps_that_hangs_is_its_own_exit_status(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(reload_cli, "PROC", tmp_path / "no-proc")
    monkeypatch.setattr(reload_cli, "TOOL_TIMEOUT", 0.3)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ps").write_text("#!/bin/sh\nsleep 10\n")
    (bin_dir / "ps").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    code, text = run(capsys, "--pid", str(os.getpid()), "--no-lint", "--dry-run")
    assert code == reload_cli.EXIT_INSPECT
    assert "timed out" in text
