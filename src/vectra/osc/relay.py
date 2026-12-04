"""Threaded HTTP JSON relay for game integrations such as Roblox HttpService."""
from __future__ import annotations
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any


class SkeletonRelay:
    """Expose the latest skeleton as JSON over a small read-only HTTP endpoint.

    GET /health returns service state. GET /skeleton returns the latest frame.
    Bind to 127.0.0.1 by default; use an explicit LAN address only on trusted networks.
    """
    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.host,self.port=host,int(port)
        if not 0<=self.port<=65535:
            raise ValueError("Relay port must be between 0 and 65535.")
        self._lock=threading.Lock()
        self._payload: dict[str, Any] = {"joints": {}, "rotations": {}, "timestamp": None}
        self._server=None
        self._thread=None

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def address(self) -> tuple[str,int]:
        if self._server is None:
            return self.host,self.port
        return self._server.server_address

    def publish(
        self,
        joints: dict[str, list[float]],
        timestamp: float | None = None,
        rotations: dict[str, list[float]] | None = None,
    ) -> None:
        with self._lock:
            self._payload = {
                "joints": joints,
                "rotations": rotations or {},
                "timestamp": timestamp,
            }

    def start(self) -> tuple[str,int]:
        if self.running:
            return self.address
        relay=self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in ("/health","/skeleton"):
                    self.send_error(404); return
                if self.path=="/health":
                    body={"status":"ok","service":"vectra-skeleton-relay"}
                else:
                    with relay._lock:
                        body=dict(relay._payload)
                encoded=json.dumps(body,separators=(",",":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type","application/json")
                self.send_header("Content-Length",str(len(encoded)))
                self.send_header("Access-Control-Allow-Origin","*")
                self.end_headers()
                self.wfile.write(encoded)
            def log_message(self,format,*args):
                return
        self._server=ThreadingHTTPServer((self.host,self.port),Handler)
        self._thread=threading.Thread(target=self._server.serve_forever,name="Vectra-HTTP-Relay",daemon=True)
        self._thread.start()
        return self.address

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown(); self._server.server_close(); self._server=None
        if self._thread is not None:
            self._thread.join(timeout=2); self._thread=None
