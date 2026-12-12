"""Every test fake listens through the one shared server base.

The plain `ThreadingHTTPServer` has a listen backlog of 5, which a burst
of simultaneous connects overflows on a loaded host. `FakeHTTPServer`
has a deep one; a fake that builds its own server would bring the flake
back.
"""

import re
from pathlib import Path

from routellm.tests.fake_upstream import FakeUpstream
from routellm.tests.http_server import BACKLOG, FakeHTTPServer

ROOT = Path(__file__).resolve().parents[1]
OWN_SERVER = re.compile(r"\b(?:Threading)?(?:HTTP|TCP)Server\b")
ALLOWED = {Path(__file__).name, "http_server.py"}


def test_the_shared_base_has_a_deep_backlog():
    assert FakeHTTPServer.request_queue_size >= 128 == BACKLOG


def test_a_fake_server_is_built_on_the_shared_base():
    fake = FakeUpstream("A")
    assert isinstance(fake.server, FakeHTTPServer)
    assert fake.server.request_queue_size >= 128


def test_no_fake_builds_its_own_http_server():
    """Any `HTTPServer` / `TCPServer` named outside the base is a fake with backlog 5."""
    offenders = sorted(
        str(path.relative_to(ROOT))
        for path in ROOT.rglob("*.py")
        if path.name not in ALLOWED and OWN_SERVER.search(path.read_text())
    )
    assert offenders == []
