"""Tiny local web UI for NinjaCam (stdlib only).

GET  /            -> ui.html
GET  /stream.mjpg -> live preview (MJPEG)
GET  /status      -> JSON status
POST /cmd         -> {"cmd": "...", "arg": ...}
"""
from __future__ import annotations

import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


class Shared:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.status = {}
        self.cmds = queue.Queue()
        self.running = True
        self.config = {}

    def publish(self, jpeg, status):
        with self.cond:
            self.jpeg = jpeg
            self.status = status
            self.seq += 1
            self.cond.notify_all()


def make_handler(shared: Shared):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "ui.html"), "rb") as fh:
                    self._send(200, fh.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/config"):
                self._send(200, json.dumps(shared.config).encode(), "application/json")
            elif self.path.startswith("/status"):
                with shared.cond:
                    st = dict(shared.status)
                self._send(200, json.dumps(st).encode(), "application/json")
            elif self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while shared.running:
                        with shared.cond:
                            shared.cond.wait_for(lambda: shared.seq != last or not shared.running, timeout=2)
                            jpg, last = shared.jpeg, shared.seq
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/cmd":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, b"bad json", "text/plain")
            shared.cmds.put((data.get("cmd"), data.get("arg")))
            self._send(200, b'{"ok":true}', "application/json")

    return H


def start_server(shared: Shared, port=8765):
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(shared))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
