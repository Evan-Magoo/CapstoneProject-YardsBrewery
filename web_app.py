"""
web_app.py - remote control panel for the can inspection rig.

Runs on any computer on the same network as the Pi (or on the Pi itself),
connects to pi_server.py over TCP, and serves the control page.

    pip install flask opencv-python numpy
    python web_app.py --pi 192.168.1.42          # then open http://localhost:8000
    python web_app.py --pi 127.0.0.1             # web app on the Pi itself

The browser never talks to the Pi directly: every button press goes
browser -> HTTP -> web_app.py -> TCP -> pi_server.py.
"""

import argparse
import itertools
import socket
import threading
import time

from flask import Flask, Response, jsonify, render_template, request

from protocol import (CONTROL_PORT, VIDEO_PORT, TOKEN, LineReader, recv_frame,
                      send_json, tune)

STATUS_POLL_SEC = 0.4
CONNECT_TIMEOUT_SEC = 3
REPLY_TIMEOUT_SEC = 8         # "run" can take a few seconds while YOLO loads


class PiLink:
    """One persistent control connection plus one video connection to the Pi."""

    def __init__(self, host):
        self.host = host
        self.status = None
        self.last_error = "Not connected"
        self.connected = False
        self._sock = self._reader = None
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._frame = None
        self._frame_time = 0.0
        self._frame_cond = threading.Condition()
        self._want_connection = host is not None
        threading.Thread(target=self._poll_loop, daemon=True).start()
        threading.Thread(target=self._video_loop, daemon=True).start()

    # ----- control connection ---------------------------------------------
    def set_host(self, host):
        with self._lock:
            self._close_locked()
            self.host = host
            self._want_connection = True
            self.last_error = "Connecting..."
        return self._ensure_connected()

    def _close_locked(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = self._reader = None
        self.connected = False

    def _ensure_connected(self):
        with self._lock:
            if self._sock is not None:
                return True
            if not self.host:
                self.last_error = "Enter the Pi's IP address"
                return False
            try:
                s = socket.create_connection((self.host, CONTROL_PORT), timeout=CONNECT_TIMEOUT_SEC)
                tune(s)
                s.settimeout(REPLY_TIMEOUT_SEC)
                self._sock, self._reader = s, LineReader(s)
                if TOKEN:
                    send_json(s, {"id": 0, "cmd": "hello", "token": TOKEN})
                    if not self._reader.read().get("ok"):
                        raise ConnectionError("the Pi rejected the access token")
                self.connected = True
                self.last_error = ""
                print(f"[WEB] Connected to {self.host}:{CONTROL_PORT}")
                return True
            except (OSError, ConnectionError, ValueError) as e:
                self._close_locked()
                self.last_error = f"Can't reach {self.host}:{CONTROL_PORT} ({e})"
                return False

    def request(self, cmd, **params):
        if not self._ensure_connected():
            return {"ok": False, "error": self.last_error}
        with self._lock:
            try:
                msg_id = next(self._ids)
                send_json(self._sock, {"id": msg_id, "cmd": cmd, **params})
                reply = self._reader.read()
                while reply.get("id") != msg_id:      # skip anything stale
                    reply = self._reader.read()
            except (OSError, ConnectionError, ValueError) as e:
                self._close_locked()
                self.last_error = f"Lost connection to {self.host} ({e})"
                return {"ok": False, "error": self.last_error}
        if reply.get("ok") and "status" in reply:
            self.status = reply["status"]
        return reply

    def _poll_loop(self):
        while True:
            if self._want_connection:
                reply = self.request("status")
                if not reply.get("ok"):
                    self.status = None
                    time.sleep(1.5)          # back off while the Pi is unreachable
            time.sleep(STATUS_POLL_SEC)

    # ----- video connection -----------------------------------------------
    def _video_loop(self):
        while True:
            host = self.host
            if not (self._want_connection and host and self.connected):
                time.sleep(0.5)
                continue
            try:
                with socket.create_connection((host, VIDEO_PORT), timeout=CONNECT_TIMEOUT_SEC) as s:
                    tune(s)
                    if TOKEN:
                        send_json(s, {"cmd": "hello", "token": TOKEN})
                        LineReader(s).read()
                    s.settimeout(None)
                    while host == self.host:
                        jpg = recv_frame(s)
                        with self._frame_cond:
                            self._frame, self._frame_time = jpg, time.time()
                            self._frame_cond.notify_all()
            except (OSError, ConnectionError, ValueError):
                time.sleep(1.0)

    def frame_age(self):
        return time.time() - self._frame_time if self._frame_time else None

    def mjpeg(self):
        last = None
        while True:
            with self._frame_cond:
                self._frame_cond.wait_for(lambda: self._frame is not last, timeout=5)
                frame = self._frame
            if frame is None or frame is last:
                continue
            last = frame
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")


app = Flask(__name__)
link = None

ALLOWED = {"run", "stop", "reset_counts", "belt_start", "belt_stop", "belt_toggle",
           "camera_jog", "camera_stop", "camera_goto", "preset", "status"}


@app.route("/")
def index():
    return render_template("yards_panel.html")


@app.route("/api/status")
def api_status():
    age = link.frame_age()
    return jsonify({
        "connected": link.connected and link.status is not None,
        "host": link.host,
        "error": link.last_error,
        "video_live": age is not None and age < 2.0,
        "pi": link.status,
    })


@app.route("/api/connect", methods=["POST"])
def api_connect():
    host = (request.get_json(silent=True) or {}).get("host", "").strip()
    if not host:
        return jsonify({"ok": False, "error": "Enter the Pi's IP address"}), 400
    ok = link.set_host(host)
    return jsonify({"ok": ok, "error": link.last_error})


@app.route("/api/command", methods=["POST"])
def api_command():
    body = request.get_json(silent=True) or {}
    cmd = body.pop("cmd", None)
    if cmd not in ALLOWED:
        return jsonify({"ok": False, "error": f"unknown command {cmd!r}"}), 400
    reply = link.request(cmd, **body)
    return jsonify(reply), (200 if reply.get("ok") else 502)


@app.route("/video_feed")
def video_feed():
    return Response(link.mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


def main():
    global link
    p = argparse.ArgumentParser(description="Can inspection web control panel")
    p.add_argument("--pi", default=None, help="IP address or hostname of the Pi running pi_server.py")
    p.add_argument("--port", type=int, default=8000, help="web page port (default 8000)")
    p.add_argument("--bind", default="0.0.0.0", help="address to serve the page on")
    args = p.parse_args()

    link = PiLink(args.pi)
    print(f"[WEB] Open http://localhost:{args.port} in a browser")
    app.run(host=args.bind, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
