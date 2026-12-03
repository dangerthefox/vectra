"""Background camera capture worker with reconnect and monotonic timestamps."""

from __future__ import annotations

import base64
import hashlib
import socket
import ssl
from http.client import HTTPSConnection
from threading import Event
from time import monotonic_ns
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from vectra.cameras.network import normalize_sha256_fingerprint
from vectra.backend.synchronization import FramePacket


class CameraPreviewWorker(QThread):
    """Capture frames off the GUI thread and retry transient network failures."""

    frame_ready = Signal(QImage)
    raw_frame_ready = Signal(object)
    frame_packet_ready = Signal(object)
    frame_timestamped = Signal(str, object)
    error_occurred = Signal(str)
    connection_changed = Signal(str)

    def __init__(
        self,
        source: int | str,
        parent=None,
        *,
        sha256_fingerprint: str | None = None,
        reconnect: bool | None = None,
        retry_initial_seconds: float = 1.0,
        retry_max_seconds: float = 15.0,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 3000,
        capture_width: int = 1920,
        capture_height: int = 1080,
        capture_fps: int = 30,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self.camera_id = str(source)
        self.display_name = "network stream" if isinstance(source, str) else f"camera {source + 1}"
        self.sha256_fingerprint = normalize_sha256_fingerprint(sha256_fingerprint)
        self.reconnect = isinstance(source, str) if reconnect is None else reconnect
        self.retry_initial_seconds = max(0.1, retry_initial_seconds)
        self.retry_max_seconds = max(self.retry_initial_seconds, retry_max_seconds)
        self.open_timeout_ms = max(500, open_timeout_ms)
        self.read_timeout_ms = max(500, read_timeout_ms)
        self.capture_width = max(160, int(capture_width))
        self.capture_height = max(120, int(capture_height))
        self.capture_fps = max(1, int(capture_fps))
        self._running = Event()
        self._frame_sequence = 0
        self._running.set()

    def _open_capture(self):
        if isinstance(self.source, str):
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms,
            ]
            try:
                return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, params)
            except (TypeError, cv2.error):
                pass
        return cv2.VideoCapture(self.source, cv2.CAP_ANY)

    def run(self) -> None:
        if (
            isinstance(self.source, str)
            and self.source.lower().startswith("https://")
            and self.sha256_fingerprint
        ):
            self._run_pinned_https_mjpeg()
            self.connection_changed.emit("Stopped")
            return

        delay = self.retry_initial_seconds
        while self._running.is_set():
            capture = self._open_capture()
            try:
                if not capture.isOpened():
                    self.connection_changed.emit("Disconnected")
                    if not self.reconnect or not self._retry("Unable to open stream.", delay):
                        break
                    delay = min(delay * 2, self.retry_max_seconds)
                    continue

                if isinstance(self.source, int):
                    # Request a detailed UVC frame before reading. Drivers may
                    # negotiate a lower supported mode; the actual frame size
                    # is reported by the calibration preview.
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_width)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_height)
                    capture.set(cv2.CAP_PROP_FPS, self.capture_fps)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                delay = self.retry_initial_seconds
                self.connection_changed.emit("Connected")
                failed = False
                while self._running.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        failed = True
                        break
                    self._emit_frame(frame)
                    self.msleep(1)

                if not self._running.is_set():
                    break
                if failed:
                    self.connection_changed.emit("Reconnecting")
                    if not self.reconnect or not self._retry("Stream stopped returning frames.", delay):
                        break
                    delay = min(delay * 2, self.retry_max_seconds)
                else:
                    break
            finally:
                capture.release()
        self.connection_changed.emit("Stopped")

    def _run_pinned_https_mjpeg(self) -> None:
        """Read an HTTPS MJPEG stream only after its leaf certificate matches the pin."""
        delay = self.retry_initial_seconds
        while self._running.is_set():
            connection: HTTPSConnection | None = None
            try:
                parsed = urlsplit(self.source)
                host = parsed.hostname
                if not host:
                    raise ValueError("Invalid HTTPS camera hostname.")
                port = parsed.port or 443
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                # The explicit SHA-256 pin is the trust anchor for self-signed cameras.
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
                timeout = max(self.open_timeout_ms, self.read_timeout_ms) / 1000
                connection = HTTPSConnection(
                    host, port, timeout=timeout, context=context,
                )
                # Open and wrap the socket explicitly. This avoids relying on
                # HTTPSConnection.connect() internals across camera TLS stacks.
                raw_socket = socket.create_connection((host, port), timeout=timeout)
                try:
                    tls_socket = context.wrap_socket(raw_socket, server_hostname=host)
                except Exception:
                    raw_socket.close()
                    raise
                connection.sock = tls_socket
                certificate = tls_socket.getpeercert(binary_form=True)
                if not certificate:
                    raise RuntimeError(
                        "TLS connected, but no peer certificate was exposed by the camera."
                    )
                actual = hashlib.sha256(certificate).hexdigest()
                path = parsed.path or "/"
                if parsed.query:
                    path += "?" + parsed.query
                headers = {"Accept": "multipart/x-mixed-replace,image/jpeg"}
                if parsed.username is not None:
                    credentials = f"{unquote(parsed.username)}:{unquote(parsed.password or '')}"
                    headers["Authorization"] = "Basic " + base64.b64encode(
                        credentials.encode("utf-8")
                    ).decode("ascii")
                # Verify the leaf certificate before sending any HTTP request.
                if actual != self.sha256_fingerprint:
                    raise RuntimeError(
                        "HTTPS certificate SHA-256 does not match the approved fingerprint. "
                        f"Received: {actual}"
                    )
                connection.request("GET", path, headers=headers)
                response = connection.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"Camera returned HTTP {response.status}.")
                if actual != self.sha256_fingerprint:
                    raise RuntimeError(
                        "HTTPS certificate SHA-256 does not match the approved fingerprint. "
                        f"Received: {actual}"
                    )
                content_type = response.getheader("Content-Type", "")
                if "multipart/" not in content_type.lower():
                    raise RuntimeError("HTTPS source is not an MJPEG multipart stream.")
                self.connection_changed.emit("Connected · SHA-256 verified")
                delay = self.retry_initial_seconds
                boundary = self._multipart_boundary(content_type)
                while self._running.is_set():
                    line = response.readline()
                    if not line:
                        raise RuntimeError("HTTPS MJPEG stream ended.")
                    if boundary not in line.strip():
                        continue
                    part_headers: dict[str, str] = {}
                    while True:
                        header_line = response.readline()
                        if not header_line or header_line in (b"\r\n", b"\n"):
                            break
                        key, separator, value = header_line.decode("latin-1").partition(":")
                        if separator:
                            part_headers[key.strip().lower()] = value.strip()
                    length = int(part_headers.get("content-length", "0"))
                    if length <= 0 or length > 20_000_000:
                        raise RuntimeError("MJPEG frame has a missing or invalid Content-Length.")
                    payload = response.read(length)
                    if len(payload) != length:
                        raise RuntimeError("Incomplete JPEG frame received.")
                    frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        self._emit_frame(frame)
            except Exception as error:
                if not self._running.is_set():
                    break
                self.connection_changed.emit("Reconnecting")
                self.error_occurred.emit(f"HTTPS camera: {error}")
                if not self.reconnect or self._running.wait(delay):
                    break
                delay = min(delay * 2, self.retry_max_seconds)
            finally:
                if connection is not None:
                    connection.close()

    @staticmethod
    def _multipart_boundary(content_type: str) -> bytes:
        for parameter in content_type.split(";")[1:]:
            key, separator, value = parameter.strip().partition("=")
            if separator and key.lower() == "boundary":
                boundary = value.strip().strip('"').encode("latin-1")
                return boundary if boundary.startswith(b"--") else b"--" + boundary
        raise RuntimeError("MJPEG response did not provide a multipart boundary.")

    def _emit_frame(self, frame) -> None:
        timestamp_ns = monotonic_ns()
        self._frame_sequence += 1
        packet = FramePacket(self.camera_id, frame.copy(), timestamp_ns, self._frame_sequence)
        self.frame_packet_ready.emit(packet)
        self.raw_frame_ready.emit(frame.copy())
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        self.frame_ready.emit(image)
        self.frame_timestamped.emit(self.camera_id, timestamp_ns)

    def _retry(self, message: str, delay: float) -> bool:
        self.error_occurred.emit(f"{self.display_name.capitalize()}: {message}")
        return not self._running.wait(delay)

    def stop(self) -> None:
        """Request shutdown; network read timeout bounds blocking reads."""
        self._running.clear()
        if self.isRunning():
            self.wait(self.open_timeout_ms + self.read_timeout_ms + 1500)
