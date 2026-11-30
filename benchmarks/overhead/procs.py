"""Start and stop the benchmark's child processes."""

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]


class ChildFailed(RuntimeError):
    """A child exited or never became healthy; the message carries its log tail."""


def _tail(path: Path, lines: int = 30) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except FileNotFoundError:
        return "<no log>"


class Child:
    """One `python -m <module>` process serving on a port it reports in a file."""

    def __init__(self, module: str, args: list[str], *, workdir: Path, env: dict, name: str):
        self.name = name
        self.port_file = workdir / f"{name}.port"
        self.log = workdir / f"{name}.log"
        self.port_file.unlink(missing_ok=True)
        pythonpath = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
        with open(self.log, "w") as log:
            self.process = subprocess.Popen(
                [sys.executable, "-m", module, "--port-file", str(self.port_file), *args],
                cwd=workdir,
                env={**env, "PYTHONPATH": pythonpath},
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        self.port: int | None = None

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def wait_ready(self, timeout: float) -> "Child":
        """Return once `GET /health` answers 200; raise `ChildFailed` otherwise."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise ChildFailed(
                    f"{self.name} exited with {self.process.returncode}:\n{_tail(self.log)}"
                )
            if self.port is None and self.port_file.exists():
                self.port = int(self.port_file.read_text())
            if self.port is not None:
                try:
                    if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                        return self
                except httpx.HTTPError:
                    pass
            time.sleep(0.1)
        self.stop()
        raise ChildFailed(f"{self.name} not healthy after {timeout:.0f}s:\n{_tail(self.log)}")

    def stop(self) -> None:
        if self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def log_tail(self) -> str:
        return _tail(self.log)
