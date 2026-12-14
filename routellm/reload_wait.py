"""`routellm-reload --wait`: read the server's reload record before and after the signal.

The record is the `config` block of `GET /health` (`routellm.reload.ReloadStatus`):
counts of reloads by result. Before signalling, the counts are read;
afterwards they are read again until one has moved, which says how the
reload ended. With `auth:` on the server shows the block only to a
known key, sent as a bearer token and never printed.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence

#: Where the server listens when its command line does not say: the
#: server's own default port, or uvicorn's when uvicorn runs it.
DEFAULT_HOST, DEFAULT_PORT, UVICORN_PORT = "127.0.0.1", 6060, 8000
#: The most of a /health answer read; a record is a few hundred bytes.
MAX_BODY = 64 * 1024
#: A wildcard listen address, and the loopback address to reach it on.
_WILDCARDS = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}
POLL_INTERVAL = 0.2
REQUEST_TIMEOUT = 5.0
#: Results, worst first: when several moved at once, the worst is told.
ORDER = ("rejected", "restart_required", "applied")


class NoStatus(Exception):
    """The server's reload record could not be read; the message says why."""


def _flag(argv: Sequence[str], name: str) -> str | None:
    for i, word in enumerate(argv):
        if word == name and i + 1 < len(argv):
            return argv[i + 1]
        if word.startswith(name + "="):
            return word.split("=", 1)[1]
    return None


def health_url(argv: Sequence[str]) -> str:
    """The base URL of a server started with `argv`, from its `--host` and `--port`.

    Without `--port`: uvicorn's default under uvicorn, the server's own
    under `routellm.openai_server`; for anything else `NoStatus`.
    """
    host = _flag(argv, "--host")
    host = DEFAULT_HOST if host is None else _WILDCARDS.get(host, host)
    port = _flag(argv, "--port")
    if port is None:
        if any("uvicorn" in word for word in argv):
            port = str(UVICORN_PORT)
        elif any("routellm.openai_server" in word for word in argv):
            port = str(DEFAULT_PORT)
        else:
            raise NoStatus("cannot tell the server's port from its command line; pass --url")
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: the key is meant for the address given, nowhere else."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise NoStatus(
            f"{req.full_url} answered with a redirect ({code}), which --wait does not "
            "follow; pass the server's own address with --url"
        )


_OPENER = urllib.request.build_opener(_NoRedirect)


def read_reloads(base_url: str, key: str | None) -> dict[str, int]:
    """The reload counts the server reports; `NoStatus` when there are none to read."""
    request = urllib.request.Request(base_url.rstrip("/") + "/health")
    if key:
        request.add_unredirected_header("authorization", f"Bearer {key}")
    try:
        with _OPENER.open(request, timeout=REQUEST_TIMEOUT) as answer:
            data = answer.read(MAX_BODY + 1)
        if len(data) > MAX_BODY:
            raise NoStatus(f"{base_url}/health answered more than {MAX_BODY} bytes")
        body = json.loads(data)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise NoStatus(f"cannot read {base_url}/health ({reason})") from None
    config = body.get("config") if isinstance(body, dict) else None
    reloads = config.get("reloads") if isinstance(config, dict) else None
    if not isinstance(reloads, dict):
        raise NoStatus(
            f"{base_url}/health shows no reload record: with auth on, name a known key "
            "with --key-env"
        )
    return {k: int(v) for k, v in reloads.items() if isinstance(v, int)}


def wait_for_result(
    base_url: str,
    key: str | None,
    before: dict[str, int],
    timeout: float,
    clock: Callable[[], float] = time.monotonic,
) -> str | None:
    """Poll until a count moves; the result that moved (worst first), or None at the timeout."""
    end = clock() + timeout
    while clock() < end:
        try:
            now = read_reloads(base_url, key)
        except NoStatus:
            now = before
        moved = [r for r in ORDER if now.get(r, 0) > before.get(r, 0)]
        if moved:
            return moved[0]
        time.sleep(POLL_INTERVAL)
    return None
