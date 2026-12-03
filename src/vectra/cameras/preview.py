"""Background camera capture worker with reconnect and monotonic timestamps."""

from __future__ import annotations

from threading import Event
from time import monotonic_ns

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage


class CameraPreviewWorker(QThread):
    """Capture frames off the GUI thread and retry transient network failures."""

    frame_ready = Signal(QImage)
    frame_timestamped = Signal(str, int)
    error_occurred = Signal(str)
    connection_changed = Signal(str)

    def __init__(
        self,
        source: int | str,
        parent=None,
        *,
        reconnect: bool | None = None,
        retry_initial_seconds: float = 1.0,
        retry_max_seconds: float = 15.0,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 3000,
    ) -> None:
        super().__init__(parent)
        self.source = source
        self.camera_id = str(source)
        self.display_name = "network stream" if isinstance(source, str) else f"camera {source + 1}"
        self.reconnect = isinstance(source, str) if reconnect is None else reconnect
        self.retry_initial_seconds = max(0.1, retry_initial_seconds)
        self.retry_max_seconds = max(self.retry_initial_seconds, retry_max_seconds)
        self.open_timeout_ms = max(500, open_timeout_ms)
        self.read_timeout_ms = max(500, read_timeout_ms)
        self._running = Event()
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
                # Some OpenCV builds/backends do not expose FFmpeg timeout params.
                pass
        return cv2.VideoCapture(self.source, cv2.CAP_ANY)

    def run(self) -> None:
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

                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                delay = self.retry_initial_seconds
                self.connection_changed.emit("Connected")
                failed = False
                while self._running.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        failed = True
                        break
                    timestamp_ns = monotonic_ns()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    height, width, channels = rgb.shape
                    image = QImage(
                        rgb.data, width, height, channels * width,
                        QImage.Format.Format_RGB888,
                    ).copy()
                    self.frame_ready.emit(image)
                    self.frame_timestamped.emit(self.camera_id, timestamp_ns)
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

    def _retry(self, message: str, delay: float) -> bool:
        self.error_occurred.emit(f"{self.display_name.capitalize()}: {message}")
        # Event.wait is interruptible: stop() wakes the worker immediately.
        return not self._running.wait(delay)

    def stop(self) -> None:
        """Request shutdown; FFmpeg read timeout bounds network read blocking."""
        self._running.clear()
        if self.isRunning():
            self.wait(self.open_timeout_ms + self.read_timeout_ms + 1500)
