"""Serve an ASGI app on a free loopback port and publish the port to a file."""

import os
import socket

import uvicorn


def serve_on_free_port(app, port_file: str, *, access_log: bool) -> None:
    """Bind 127.0.0.1 on a port the kernel picks, write it to `port_file`, serve.

    Binding here and handing the socket to uvicorn leaves no window in
    which another process could take the port. The file is written by
    rename so a reader never sees a partial number.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    partial = f"{port_file}.partial"
    with open(partial, "w") as handle:
        handle.write(str(sock.getsockname()[1]))
    os.replace(partial, port_file)
    config = uvicorn.Config(app, access_log=access_log, log_level=None if access_log else "warning")
    uvicorn.Server(config).run(sockets=[sock])
