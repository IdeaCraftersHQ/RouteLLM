"""Real upstream bytes for tests, replayed through the xrr HTTP proxy.

`xrr http serve` is a record/replay HTTP proxy in its own process. A test
points an endpoint's `api_base` at it (in a subprocess server or in
process); the proxy answers from committed cassettes. Recording is a
separate, explicit run against a real model server: the Go proxy reaches
the upstream, while the Python test process stays behind the socket
blocker and only talks to 127.0.0.1.

Modes, from the environment:

* replay (default, and the only mode CI uses): answers come from
  `cassettes/<suite>/<test>/`; the upstream is never contacted. A request
  with no recorded answer fails the test, naming xrr's nearest recorded
  request.
* `XRR_MODE=record` plus `ROUTELLM_XRR_UPSTREAM=<base URL>`: forwards to
  that server and rewrites the cassettes. Without the upstream variable a
  recording run refuses to start.

The binary is `$XRR_BIN`, else `xrr` on `PATH`. When it is missing, or too
old to have `http serve`, the tests skip -- unless `ROUTELLM_REQUIRE` lists `xrr`
(or `ROUTELLM_REQUIRE_XRR=1`, its alias), which turns that into a failure so a job meant to run them cannot pass
by skipping. Install: DEVELOPING.md, "Cassette tests".
"""

from __future__ import annotations

import base64
import functools
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import yaml

from routellm.tests import optional
from routellm.tests.subproc import WAIT_DEADLINE

ENV_BIN = "XRR_BIN"
ENV_MODE = "XRR_MODE"
ENV_UPSTREAM = "ROUTELLM_XRR_UPSTREAM"
ENV_REQUIRE = optional.ENV_XRR

RECORD, REPLAY = "record", "replay"

#: The xrr source commit the cassettes were recorded and are replayed with.
XRR_COMMIT = "d132584c27077647afe1d869847e86246144707a"
INSTALL_HINT = (
    "install the xrr binary (see DEVELOPING.md, 'Cassette tests': build "
    f"github.com/hop-top/poly-xrr at {XRR_COMMIT[:7]}, go/cmd/xrr) and put it "
    f"on PATH or set {ENV_BIN}"
)

TESTS_DIR = Path(__file__).resolve().parent
CASSETTES = TESTS_DIR / "cassettes"
#: Match rules: which parts of a request body pick its answer.
ROUTES = TESTS_DIR / "xrr_routes.yaml"

#: Request-log outcomes that mean the request was served as asked.
_SERVED = {"recorded", "replayed"}


def _ollama_show(body: dict) -> dict:
    """What litellm reads of an Ollama `/api/show` answer, nothing else.

    The full answer carries the server's Modelfile, whose `FROM` line is a
    path on the recording machine, plus license text and timestamps.
    litellm reads the template (tool support) and the context length.
    """
    info = body.get("model_info") or {}
    return {
        "template": body.get("template", ""),
        "capabilities": body.get("capabilities", []),
        "details": body.get("details", {}),
        "model_info": {k: v for k, v in info.items() if k.endswith("context_length")},
    }


class UnusableRecording(Exception):
    """A recorded answer that must not become a cassette (an error, no count)."""


def _count_tokens(body: dict) -> dict:
    """Only the count: nothing else of the answer is kept."""
    if not isinstance(body.get("input_tokens"), int):
        error = body.get("error") if isinstance(body.get("error"), dict) else {}
        raise UnusableRecording(
            f"count_tokens answered without a count: {error.get('type', 'no input_tokens')}: "
            f"{error.get('message', '')}"
        )
    return {"input_tokens": body["input_tokens"]}


#: Recorded answers rewritten before they are kept, by request path.
SCRUB_ANSWERS = {"/api/show": _ollama_show, "/v1/messages/count_tokens": _count_tokens}

#: Response headers kept for these paths (the rest, request ids and the
#: like, are dropped when recording).
KEEP_HEADERS = {"/v1/messages/count_tokens": ("Content-Type",)}


# -- the binary ---------------------------------------------------------------


@functools.cache
def _probe(binary: str) -> str | None:
    """None when `binary` has `http serve`, else why it is unusable."""
    try:
        out = subprocess.run(
            [binary, "http", "serve", "-h"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{binary} cannot run: {exc}"
    text = out.stdout + out.stderr
    if "-upstream" not in text or "-cassettes" not in text:
        return f"{binary} has no `http serve` (too old?)"
    return None


def find_xrr() -> tuple[str | None, str | None]:
    """`(binary, None)` when usable, else `(None, reason)`."""
    named = os.environ.get(ENV_BIN)
    binary = named or shutil.which("xrr")
    if not binary:
        return None, "xrr not found"
    if named and not os.access(named, os.X_OK):
        return None, f"{ENV_BIN}={named} is not an executable file"
    problem = _probe(binary)
    return (None, problem) if problem else (binary, None)


def require_xrr(mode: str = REPLAY) -> str:
    """The binary, or skip (fail when the `xrr` group is required, or when recording)."""
    binary, reason = find_xrr()
    if binary:
        return binary
    message = f"cassette test needs xrr: {reason}; {INSTALL_HINT}"
    if mode == RECORD:
        pytest.fail(f"{message} ({ENV_MODE}=record)", pytrace=False)
    optional.absent("xrr", message)


# -- settings -----------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    mode: str
    upstream: str | None


def settings() -> Settings:
    """Mode and upstream from the environment; fail on a bad combination."""
    mode = os.environ.get(ENV_MODE) or REPLAY
    if mode not in (RECORD, REPLAY):
        pytest.fail(f"{ENV_MODE}={mode!r}: cassette tests take record or replay", pytrace=False)
    upstream = os.environ.get(ENV_UPSTREAM) or None
    if mode == RECORD and os.environ.get("CI"):
        pytest.fail(f"{ENV_MODE}=record under CI: CI only replays", pytrace=False)
    if mode == RECORD and not upstream:
        pytest.fail(
            f"{ENV_MODE}=record needs {ENV_UPSTREAM}=<base URL of the real server>; "
            "refusing to record without an explicit upstream",
            pytrace=False,
        )
    return Settings(mode, upstream)


def cassette_dir(suite: str, test: str) -> Path:
    """`cassettes/<suite>/<test>/`, the test name made filesystem-safe."""
    return CASSETTES / suite / re.sub(r"[^A-Za-z0-9_.-]+", "-", test).strip("-")


# -- the proxy ----------------------------------------------------------------


@dataclass
class Served:
    """One answer the proxy gave, read back from its cassette.

    `body` is the response body for a plain answer; `events` the `data:`
    payloads of a server-sent-event stream, in order.
    """

    path: str
    status: int
    body: str | None = None
    events: list[str] = field(default_factory=list)

    def json(self) -> Any:
        return json.loads(self.body or "null")

    def chunks(self) -> list[Any]:
        """The JSON `data:` payloads of a stream, `[DONE]` left out."""
        return [json.loads(e) for e in self.events if e != "[DONE]"]


class XrrUpstream:
    """`xrr http serve` on a free loopback port, for one test."""

    def __init__(self, binary: str, cassettes: Path, workdir: Path, s: Settings):
        self.binary = binary
        self.cassettes = cassettes
        self.workdir = workdir
        self.settings = s
        self.log = workdir / "requests.jsonl"
        self.report_file = workdir / "report.json"
        self.url = ""
        self._proc: subprocess.Popen | None = None
        self._stderr = workdir / "stderr.txt"

    # lifecycle ----------------------------------------------------------

    def start(self) -> XrrUpstream:
        if self.settings.mode == REPLAY and not self.cassettes.is_dir():
            pytest.fail(
                f"no cassettes at {self.cassettes.relative_to(TESTS_DIR)}; record them "
                f"({ENV_MODE}=record {ENV_UPSTREAM}=...), see DEVELOPING.md",
                pytrace=False,
            )
        self.cassettes.mkdir(parents=True, exist_ok=True)
        if self.settings.mode == RECORD:
            # A recording replaces the test's cassettes as a whole, so a
            # request the test no longer makes leaves nothing behind.
            for stale in self.cassettes.glob("*.yaml"):
                stale.unlink()
        home = self.workdir / "home"
        home.mkdir(exist_ok=True)
        # Only the flags below configure the proxy: no XRR_* variable, no
        # user config file, no ./.xrr.yaml (cwd is the empty workdir).
        env = {k: v for k, v in os.environ.items() if not k.startswith("XRR_")}
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / "config"))
        argv = [
            self.binary,
            "http",
            "serve",
            "--mode",
            self.settings.mode,
            "--cassettes",
            str(self.cassettes),
            "--config",
            str(ROUTES),
            "--listen",
            "127.0.0.1:0",
            "--request-log",
            str(self.log),
            "--report-file",
            str(self.report_file),
        ]
        if self.settings.upstream:
            # Passed in replay too: replay never contacts it, which a run
            # with a wrong value demonstrates.
            argv += ["--upstream", self.settings.upstream]
        with open(self._stderr, "wb") as err:
            self._proc = subprocess.Popen(
                argv,
                cwd=self.workdir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err,
            )
        self.url = self._read_url()
        return self

    def _read_url(self) -> str:
        sel = selectors.DefaultSelector()
        sel.register(self._proc.stdout, selectors.EVENT_READ)
        ready = sel.select(timeout=WAIT_DEADLINE)
        sel.close()
        line = self._proc.stdout.readline() if ready else b""
        if not line:
            self._kill()
            pytest.fail(f"xrr http serve did not start: {self._stderr_text()}", pytrace=False)
        return json.loads(line)["url"]

    def close(self) -> None:
        """Stop the proxy; fail if any request was not served as asked."""
        if self._proc is None:
            return
        problems = self._problems()
        self._proc.send_signal(signal.SIGTERM)
        try:
            self._proc.wait(timeout=WAIT_DEADLINE)
        except subprocess.TimeoutExpired:
            self._kill()
        self._proc.stdout.close()
        self._proc = None
        if self.settings.mode == RECORD:
            self._scrub()
        report = self._report()
        if not problems and report.get("failed"):
            problems = [f"report: {json.dumps(report.get('calls'))}"]
        if problems:
            pytest.fail(self._explain(problems), pytrace=False)

    def _scrub(self) -> None:
        """Rewrite recorded answers listed in `SCRUB_ANSWERS`."""
        for req in self.cassettes.glob("http-*.req.yaml"):
            path = urllib.parse.urlsplit(yaml.safe_load(req.read_text())["payload"]["url"]).path
            scrub = SCRUB_ANSWERS.get(path)
            resp = req.with_name(req.name.replace(".req.yaml", ".resp.yaml"))
            if scrub is None or not resp.exists():
                continue
            doc = yaml.safe_load(resp.read_text(encoding="utf-8"))
            body = json.loads(doc["payload"]["body"])
            try:
                kept = scrub(body)
            except UnusableRecording as exc:
                # An error answer never becomes a cassette: drop the pair and say why.
                req.unlink()
                resp.unlink()
                pytest.fail(f"recording refused for {path}: {exc}", pytrace=False)
            doc["payload"]["body"] = json.dumps(kept, separators=(",", ":"))
            keep = KEEP_HEADERS.get(path)
            if keep is not None:
                headers = doc["payload"].get("headers") or {}
                doc["payload"]["headers"] = {
                    k: v for k, v in headers.items() if k.lower() in {h.lower() for h in keep}
                }
            resp.write_text(
                yaml.safe_dump(doc, sort_keys=False, width=1 << 20, allow_unicode=True),
                encoding="utf-8",
            )

    def _kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()

    # checks -------------------------------------------------------------

    def entries(self) -> list[dict]:
        try:
            text = self.log.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def check(self) -> None:
        """Fail now if a request so far missed, was refused or errored.

        Call it right after the code under test ran, before asserting on
        what it returned, so a miss reads as a miss and not as whatever
        the code made of xrr's 424.
        """
        problems = self._problems()
        if problems:
            pytest.fail(self._explain(problems), pytrace=False)

    def _problems(self) -> list[str]:
        out = []
        for entry in self.entries():
            if entry.get("outcome") in _SERVED:
                continue
            line = (
                f"{entry.get('outcome')}: {entry.get('method')} {entry.get('path')} "
                f"route {entry.get('route')} fingerprint {entry.get('fingerprint')} "
                f"ordinal {entry.get('ordinal')} ({entry.get('detail', '')})"
            )
            nearest = self._nearest(entry)
            if nearest is not None:
                line += "\n  nearest recorded: " + json.dumps(nearest, indent=1)
            out.append(line)
        return out

    def _nearest(self, entry: dict) -> Any:
        """xrr's own `nearest` hint for a missed request, or None.

        The hint is only in the 424 body, which went to the code under
        test. Every route in xrr_routes.yaml keys on top-level fields
        named by their pointer, so the logged key rebuilds a body with
        the same key; asking the still-running proxy for it again
        returns the same miss, hint included.
        """
        if entry.get("outcome") != "miss" or self._proc is None or not entry.get("key"):
            return None
        try:
            parts = json.loads(entry["key"])["key"]
            body = {
                name[1:]: value
                for name, value in parts.items()
                if name.startswith("/") and "/" not in name[1:] and value is not None
            }
            request = urllib.request.Request(
                self.url + entry["path"],
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
                method=entry.get("method", "POST"),
            )
            urllib.request.urlopen(request, timeout=WAIT_DEADLINE)
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read())["xrr"]["nearest"]
            except (ValueError, KeyError, TypeError):
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return None

    def _report(self) -> dict:
        try:
            return json.loads(self.report_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def _stderr_text(self) -> str:
        try:
            return self._stderr.read_text(encoding="utf-8", errors="replace")[-3000:]
        except FileNotFoundError:
            return ""

    def _explain(self, problems: list[str]) -> str:
        where = self.cassettes.relative_to(TESTS_DIR)
        return (
            f"xrr ({self.settings.mode}) did not serve every request from {where}:\n"
            + "\n".join(problems)
            + f"\nxrr stderr (its count includes the hint request above):\n{self._stderr_text()}"
            + "\nIf the request changed on purpose, re-record (DEVELOPING.md, 'Cassette tests')."
        )

    # what was served ----------------------------------------------------

    def served(self) -> list[Served]:
        """Every answer given so far, in request order, from its cassette."""
        self.check()
        return [self._answer(entry) for entry in self.entries()]

    def _answer(self, entry: dict) -> Served:
        fp, n = entry["fingerprint"], entry.get("ordinal", 0)
        suffix = "" if n == 0 else f".{n}"
        plain = self.cassettes / f"http-{fp}{suffix}.resp.yaml"
        if not entry.get("stream") and plain.exists():
            payload = yaml.safe_load(plain.read_text(encoding="utf-8"))["payload"]
            return Served(entry["path"], payload.get("status", 200), body=payload.get("body"))
        resp = self._stream_file(fp, n)
        doc = yaml.safe_load(resp.read_text(encoding="utf-8"))
        events = []
        for frame in doc.get("stream", {}).get("frames") or []:
            raw = (
                base64.b64decode(frame["message_b64"]).decode("utf-8")
                if "message_b64" in frame
                else frame["message_text"]
            )
            events += [ln[5:].strip() for ln in raw.splitlines() if ln.startswith("data:")]
        return Served(entry["path"], doc["payload"].get("status", 200), events=events)

    def _stream_file(self, fp: str, n: int) -> Path:
        for req in sorted(self.cassettes.glob("sse-*.req.yaml")):
            payload = yaml.safe_load(req.read_text(encoding="utf-8"))["payload"]
            same = fp in (req.name.split(".")[0][4:], payload.get("http_fingerprint"))
            if same and payload.get("ordinal", 0) == n:
                return req.with_name(req.name.replace(".req.yaml", ".resp.yaml"))
        raise AssertionError(f"no cassette file for fingerprint {fp} ordinal {n}")


def start(request: pytest.FixtureRequest, workdir: Path) -> XrrUpstream:
    """Start the proxy for `request`'s test: suite = module, one dir per test."""
    s = settings()
    binary = require_xrr(s.mode)
    suite = Path(str(request.node.fspath)).stem
    return XrrUpstream(binary, cassette_dir(suite, request.node.name), workdir, s).start()
