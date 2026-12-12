"""The one HTTP server base every in-process test fake listens with.

`socketserver`'s default listen backlog is 5. A burst of simultaneous
connects (a gateway spilling a dozen requests at once) overflows it on a
loaded host and the kernel resets the surplus, so a fake built on the
plain `ThreadingHTTPServer` makes a burst test flaky. Every fake uses
`FakeHTTPServer` instead.
"""

from http.server import ThreadingHTTPServer

#: Listen backlog of a test fake; no fake's burst comes near it.
BACKLOG = 128


class FakeHTTPServer(ThreadingHTTPServer):
    """`ThreadingHTTPServer` with a backlog that survives a connect burst."""

    request_queue_size = BACKLOG
    daemon_threads = True
