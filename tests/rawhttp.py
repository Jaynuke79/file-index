"""Raw-socket HTTP helpers for tests that must see exactly what is on the wire.

urllib and http.client hide the bytes that follow a response, which is where
request smuggling shows up, so these read one response byte-exactly and then
require the connection to end.
"""

from __future__ import annotations

import socket

TIMEOUT = 5.0


def connect(port: int, host: str = "127.0.0.1") -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.settimeout(TIMEOUT)
    sock.connect((host, port))
    return sock


def read_response(sock: socket.socket, pending: bytes = b"") -> tuple[int, dict, bytes, bytes]:
    """Read one response with a Content-Length body.

    Returns (status, headers, body, bytes already received past the body).
    Header names are lower-cased; each maps to the list of its values.
    """
    buf = pending
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            raise AssertionError(f"connection ended before a full response head: {buf!r}")
        buf += chunk
    head, rest = buf.split(b"\r\n\r\n", 1)
    lines = head.decode("latin-1").split("\r\n")
    assert lines[0].startswith("HTTP/1."), f"not a status line: {lines[0]!r}"
    status = int(lines[0].split()[1])
    headers: dict[str, list[str]] = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers.setdefault(name.strip().lower(), []).append(value.strip())
    length = int(headers["content-length"][0])
    while len(rest) < length:
        chunk = sock.recv(65536)
        if not chunk:
            raise AssertionError("connection ended inside the response body")
        rest += chunk
    return status, headers, rest[:length], rest[length:]


def assert_closed_after(sock: socket.socket, leftover: bytes) -> None:
    """Nothing may follow the first response, and the server must end the
    connection. A reset counts as ended: Linux answers a close with unread
    request bytes in the receive buffer with RST instead of FIN."""
    extra = leftover
    try:
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            extra += chunk
    except ConnectionResetError:
        pass
    except TimeoutError:
        raise AssertionError(
            f"connection still open {TIMEOUT}s after the response; extra bytes: {extra!r}"
        ) from None
    assert extra == b"", f"bytes after the first response: {extra!r}"
