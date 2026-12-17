"""
Wire protocol shared by pi_server.py (runs on the Raspberry Pi) and
web_app.py (runs on the Pi or on any computer on the same network).

Two TCP connections are used:

  CONTROL_PORT (5050)  newline-delimited JSON, request -> response.
                       Request:  {"id": 7, "cmd": "belt_start", "direction": "right"}
                       Response: {"id": 7, "ok": true, "status": {...}}
                                 {"id": 7, "ok": false, "error": "..."}

  VIDEO_PORT (5051)    server pushes preview frames: 4-byte big-endian length,
                       then that many bytes of JPEG.

If the environment variable CAN_LINK_TOKEN is set on the Pi, every client must
open each connection with {"cmd": "hello", "token": "<same value>"} first.
"""

import json
import os
import socket
import struct

CONTROL_PORT = 5050
VIDEO_PORT = 5051
MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_LINE_BYTES = 64 * 1024

TOKEN = os.environ.get("CAN_LINK_TOKEN", "")


def send_json(sock, obj):
    sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))


class LineReader:
    """Reads newline-delimited JSON messages from a socket."""

    def __init__(self, sock):
        self._sock = sock
        self._buf = b""

    def read(self):
        while b"\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("connection closed")
            self._buf += chunk
            if len(self._buf) > MAX_LINE_BYTES:
                raise ValueError("message too long")
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))


def send_frame(sock, jpeg_bytes):
    sock.sendall(struct.pack(">I", len(jpeg_bytes)) + jpeg_bytes)


def _recv_exact(sock, n):
    data = bytearray()
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("connection closed")
        data.extend(chunk)
    return bytes(data)


def recv_frame(sock):
    (length,) = struct.unpack(">I", _recv_exact(sock, 4))
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"frame too large ({length} bytes)")
    return _recv_exact(sock, length)


def tune(sock):
    """Low-latency settings for small control messages."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
