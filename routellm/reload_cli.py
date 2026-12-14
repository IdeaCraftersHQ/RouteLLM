"""Reload a running server's config: lint it first, then send SIGHUP.

    routellm-reload (--pid PID | --pidfile PATH | --launchd LABEL)
                    (--lint COMMAND ... | --no-lint)
                    [--workers] [--expect TEXT] [--lint-timeout SECONDS] [--dry-run]
                    [--wait [--wait-timeout SECONDS] [--url URL] [--key-env VAR]]

Also `python -m routellm.reload_cli`. A SIGHUP reload validates the
config as a start does and keeps the old one when it fails (see
`routellm.reload`), but it does not run a deployment's own preflight
check, the one its start script runs before the server starts. This
runs that check first, and signals the server only when it passes.

The server is found by its pid, a file holding the pid, or a launchd
job label (`launchctl list LABEL`, which sees the caller's own launchd
domain only: a LaunchDaemon needs root). Its command line must contain
`--expect` (default `routellm.openai_server`, which both
`python -m routellm.openai_server` and `uvicorn --factory
routellm.openai_server:create_app_from_env` carry), so a stale pid now
held by another process is never signalled. With `--workers` the server is a
`--workers N` parent: each worker under it is signalled (a child whose
command line carries multiprocessing's `spawn_main` or
`--multiprocessing-fork`, or `--expect`), never the parent, whose own
SIGHUP restarts every worker, and never its other children, such as
multiprocessing's resource tracker, which SIGHUP would end. A parent
that has workers is refused without `--workers`. Processes are read
from `/proc` where there is one, else with `ps` and `pgrep`.

Each `--lint` is one command, split as a shell would split it but run
without a shell, in this process's environment; every one must exit 0
within `--lint-timeout` seconds (default 120), or it is stopped.
`--no-lint` sends the signal without one. The lint's own output is
passed through; this command prints pids and its own messages, never a
command line, an argument or an environment value.

Exit status: 0 signal sent (or, with `--dry-run`, would be); 1 a lint
failed, timed out or could not run; 2 usage, or a workers parent
without `--workers`; 3 no server: nothing at the pid, the pidfile
missing or unreadable, the launchd job not loaded or not running, the
process not a routellm server, or no worker under it; 4 the signal
could not be sent (permission); 5 the processes could not be looked
at (no `/proc`, and `ps` or `pgrep` missing or hung). The server is
looked up again after the lint.

`--wait` (one process only, never with `--workers`: the counts are per
worker) reads the reload record on the server's `/health` before the
signal, then until a count moves (`routellm.reload_wait`). The URL is
`--url`, else built from the server's `--host` and `--port` (without
`--port`: 8000 under uvicorn, 6060 under `routellm.openai_server`);
with `auth:` on, `--key-env VAR` names the variable holding a key,
sent as a bearer token to that address only (a redirect is refused)
and never printed. `--url` and `--key-env` need `--wait`. Its exit
status: 0 applied; 6 rejected; 7 applied except restart-only sections;
8 nothing counted within `--wait-timeout` (default 30 s); 9 no record
to read before the signal (unreachable, a redirect, an answer that is
not a record, or hidden without a key), so nothing was sent.
Without `--wait`, exit 0 means the signal was delivered, not that the
reload applied: the server logs that, and reports it on `/health` and
`/metrics`.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from routellm.reload_wait import NoStatus, health_url, read_reloads, wait_for_result

__all__ = ["health_url", "main"]

EXIT_OK = 0
EXIT_LINT = 1
EXIT_USAGE = 2
EXIT_NO_SERVER = 3
EXIT_SIGNAL = 4
EXIT_INSPECT = 5
EXIT_REJECTED = 6
EXIT_RESTART_REQUIRED = 7
EXIT_WAIT_TIMEOUT = 8
EXIT_NO_STATUS = 9
WAIT_TIMEOUT = 30.0

PROG = "routellm-reload"
DEFAULT_EXPECT = "routellm.openai_server"
TOOL_TIMEOUT = 10
LINT_TIMEOUT = 120.0
#: Where Linux shows processes; read instead of running `ps` and `pgrep`.
PROC = Path("/proc")
#: What a `--workers` child's command line carries: multiprocessing's spawn
#: entry. The resource tracker, also a child, carries neither.
WORKER_MARKS = ("spawn_main", "--multiprocessing-fork")

_LAUNCHD_PID = re.compile(r'"PID"\s*=\s*(\d+)\s*;')


class NoServer(Exception):
    """No server to signal; the message says why."""


class CannotInspect(Exception):
    """The processes cannot be looked at here (no `/proc`, no `ps`, or it hung)."""


class WorkersParent(Exception):
    """The server runs workers, and `--workers` was not given."""


class LintFailed(Exception):
    """A lint command failed or could not run; the message says which, by position."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Lint the config, then send the running server SIGHUP to reload it.",
    )
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--pid", type=int, help="The server's process id.")
    where.add_argument("--pidfile", type=Path, help="A file holding the server's process id.")
    where.add_argument(
        "--launchd", metavar="LABEL", help="The launchd job label that runs the server."
    )
    lint = parser.add_mutually_exclusive_group(required=True)
    lint.add_argument(
        "--lint",
        action="append",
        metavar="COMMAND",
        help="A preflight command that must exit 0 first; repeat for several.",
    )
    lint.add_argument("--no-lint", action="store_true", help="Signal without a preflight.")
    parser.add_argument(
        "--workers",
        action="store_true",
        help="The server runs --workers N: signal each worker, not the parent.",
    )
    parser.add_argument(
        "--expect",
        default=DEFAULT_EXPECT,
        metavar="TEXT",
        help=f"Text the server's command line must contain (default {DEFAULT_EXPECT!r}).",
    )
    parser.add_argument(
        "--lint-timeout",
        type=float,
        default=LINT_TIMEOUT,
        metavar="SECONDS",
        help=f"Stop a lint command that runs longer, as a failure (default {LINT_TIMEOUT:g}).",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Lint and find the server; send nothing."
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="After the signal, read /health until the reload is counted; exit by its result.",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=WAIT_TIMEOUT,
        metavar="SECONDS",
        help=f"How long --wait reads /health (default {WAIT_TIMEOUT:g}).",
    )
    parser.add_argument(
        "--url",
        metavar="URL",
        help="The server's base URL for --wait; default from its --host and --port.",
    )
    parser.add_argument(
        "--key-env",
        metavar="VAR",
        help="With auth on: the environment variable holding a key /health accepts.",
    )
    return parser


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.wait and (args.url or args.key_env):
        parser.error("--url and --key-env are for --wait; add --wait or leave them out")
    if args.wait and args.workers:
        parser.error(
            "--wait reads one process's /health, and the reload counts are per worker: "
            "a request reaches one worker only. Signal the workers without --wait."
        )
    return args


def _tool(*argv: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=TOOL_TIMEOUT, check=False
        )
    except FileNotFoundError:
        raise CannotInspect(f"`{argv[0]}` is not available here") from None
    except subprocess.TimeoutExpired:
        raise CannotInspect(f"`{argv[0]}` timed out after {TOOL_TIMEOUT:g} s") from None


def _has_proc() -> bool:
    return (PROC / "self" / "cmdline").is_file()


def _from_pidfile(path: Path) -> int:
    try:
        text = path.read_text().strip()
    except OSError as exc:
        raise NoServer(f"no server: cannot read pidfile {path} ({exc.strerror})") from None
    if not text.isdigit() or int(text) <= 0:
        raise NoServer(f"no server: pidfile {path} holds no process id")
    return int(text)


def _from_launchd(label: str) -> int:
    if shutil.which("launchctl") is None:
        raise NoServer("no server: launchctl is not available here")
    found = _tool("launchctl", "list", label)
    if found.returncode != 0:
        raise NoServer(f"no server: launchd job {label} is not loaded")
    match = _LAUNCHD_PID.search(found.stdout)
    if match is None:
        raise NoServer(f"no server: launchd job {label} is loaded but not running")
    return int(match.group(1))


def _command_line(pid: int) -> str:
    """The process's command line, or NoServer when there is no such process."""
    if _has_proc():
        try:
            raw = (PROC / str(pid) / "cmdline").read_bytes()
        except OSError:
            raw = b""
        text = raw.replace(b"\0", b" ").decode(errors="replace").strip()
    else:
        found = _tool("ps", "-o", "args=", "-p", str(pid))
        text = found.stdout.strip() if found.returncode == 0 else ""
    if not text:
        raise NoServer(f"no server: no process {pid}")
    return text


def _children(pid: int) -> list[int]:
    """Every direct child of `pid`."""
    text = None
    if _has_proc():
        # Each thread's list; a kernel without them (no CONFIG_PROC_CHILDREN),
        # or a thread gone while read, leaves it to `pgrep`.
        read = []
        for path in (PROC / str(pid) / "task").glob("*/children"):
            try:
                read.append(path.read_text())
            except OSError:
                continue
        text = " ".join(read) if read else None
    if text is None:
        text = _tool("pgrep", "-P", str(pid)).stdout
    return sorted({int(word) for word in text.split() if word.isdigit()})


def _workers(pid: int, expect: str) -> list[int]:
    """The children of `pid` that are workers: spawned by multiprocessing, or the server."""
    found = []
    for kid in _children(pid):
        try:
            line = _command_line(kid)
        except NoServer:
            continue
        if any(mark in line for mark in WORKER_MARKS) or (expect and expect in line):
            found.append(kid)
    return found


def targets(args: argparse.Namespace) -> list[int]:
    """The pids to signal: the server's, or its workers' with `--workers`.

    Raises
    ------
    NoServer
        When there is none; the message never quotes the command line.
    """
    if args.pid is not None:
        if args.pid <= 0:
            raise NoServer(f"no server: {args.pid} is not a process id")
        pid = args.pid
    elif args.pidfile is not None:
        pid = _from_pidfile(args.pidfile)
    else:
        pid = _from_launchd(args.launchd)
    if args.expect and args.expect not in _command_line(pid):
        raise NoServer(
            f"no server: process {pid} is not a routellm server "
            f"(its command line lacks {args.expect!r})"
        )
    workers = _workers(pid, args.expect)
    if args.workers:
        if not workers:
            raise NoServer(f"no server: process {pid} has no worker processes")
        return workers
    if workers:
        raise WorkersParent(
            f"process {pid} runs {len(workers)} worker(s): pass --workers to signal them; "
            "SIGHUP to it would restart every worker, not reload"
        )
    return [pid]


def lint(commands: list[str], timeout: float = LINT_TIMEOUT) -> None:
    """Run each command in turn; the first that does not exit 0 in time raises `LintFailed`."""
    for n, command in enumerate(commands, 1):
        which = f"lint command {n}" if len(commands) > 1 else "lint command"
        try:
            argv = shlex.split(command)
        except ValueError:
            raise LintFailed(f"{which} could not run: it does not parse") from None
        if not argv:
            raise LintFailed(f"{which} could not run: it is empty")
        try:
            done = subprocess.run(argv, check=False, timeout=timeout)
        except OSError as exc:
            raise LintFailed(f"{which} could not run ({exc.strerror})") from None
        except subprocess.TimeoutExpired:
            raise LintFailed(f"lint failed: {which} timed out after {timeout:g} s") from None
        if done.returncode != 0:
            raise LintFailed(f"lint failed: {which} exited {done.returncode}")


def _say(text: str, err: bool = False) -> None:
    print(f"{PROG}: {text}", file=sys.stderr if err else sys.stdout)


def main(argv: list[str] | None = None) -> int:
    """Lint, find the server, signal it; the exit status is in the module docstring."""
    args = _parse(argv)
    key = None
    if args.wait and args.key_env:
        key = os.environ.get(args.key_env)
        if not key:
            _say(f"--key-env {args.key_env}: that variable is not set", err=True)
            return EXIT_USAGE
    sighup = getattr(signal, "SIGHUP", None)
    if sighup is None:
        _say("this platform has no SIGHUP, so no reload", err=True)
        return EXIT_USAGE
    try:
        pids = targets(args)
        if not args.no_lint:
            lint(args.lint, args.lint_timeout)
        # Again after the lint, which may take a while: the server may
        # have stopped, and its pid gone to another process.
        pids = targets(args)
        if args.wait:
            url = args.url or health_url(_command_line(pids[0]).split())
            before = read_reloads(url, key)
    except NoStatus as exc:
        _say(f"{exc}; not reloading", err=True)
        return EXIT_NO_STATUS
    except NoServer as exc:
        _say(str(exc), err=True)
        return EXIT_NO_SERVER
    except LintFailed as exc:
        _say(f"{exc}; not reloading", err=True)
        return EXIT_LINT
    except WorkersParent as exc:
        _say(str(exc), err=True)
        return EXIT_USAGE
    except CannotInspect as exc:
        _say(f"cannot look at processes: {exc}; not reloading", err=True)
        return EXIT_INSPECT
    named = ", ".join(str(p) for p in pids)
    if args.dry_run:
        _say(f"dry run: would send SIGHUP to pid {named}")
        return EXIT_OK
    for pid in pids:
        try:
            os.kill(pid, sighup)
        except ProcessLookupError:
            _say(f"no server: process {pid} exited before the signal", err=True)
            return EXIT_NO_SERVER
        except PermissionError:
            _say(f"not permitted to signal process {pid}", err=True)
            return EXIT_SIGNAL
    if not args.wait:
        _say(f"SIGHUP sent to pid {named}; the server log says whether the reload applied")
        return EXIT_OK
    result = wait_for_result(url, key, before, args.wait_timeout)
    if result is None:
        _say(
            f"SIGHUP sent to pid {named}; timed out after {args.wait_timeout:g} s "
            "waiting for the reload to be counted",
            err=True,
        )
        return EXIT_WAIT_TIMEOUT
    if result == "rejected":
        _say("reload rejected: still serving the previous config (see the server log)", err=True)
        return EXIT_REJECTED
    if result == "restart_required":
        _say("reload applied, except sections that need a restart (see the server log)", err=True)
        return EXIT_RESTART_REQUIRED
    _say(f"reload applied (pid {named})")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
