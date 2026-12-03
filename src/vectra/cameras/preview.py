"""Background camera capture worker used by live preview widgets."""

from __future__ import annotations

from threading import Event

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage


class CameraPreviewWorker(QThread):
    """Capture frames off the GUI thread and emit detached Qt images."""

    frame_ready = Signal(QImage)
    error_occurred = Signal(str)

    def __init__(self, source: int | str, parent=None) -> None:
        super().__init__(parent)
        self.source = source
        self.display_name = (
            "network stream" if isinstance(source, str) else f"camera {source + 1}"
        )
        self._running = Event()
        self._running.set()

    def run(self) -> None:
        capture = cv2.VideoCapture(self.source, cv2.CAP_ANY)
        try:
            if not capture.isOpened():
                self.error_occurred.emit(
                    f"Unable to open {self.display_name}."
                )
                return

            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while self._running.is_set():
                ok, frame = capture.read()
                if not ok:
                    self.error_occurred.emit(
                        f"{self.display_name.capitalize()} stopped returning frames."
                    )
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                image = QImage(
                    rgb.data,
                    width,
                    height,
                    channels * width,
                    QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(image)
                self.msleep(1)
        finally:
            capture.release()
            self._running.clear()

    def stop(self) -> None:
        """Request capture shutdown and wait for the device handle to release."""
        self._running.clear()
        if self.isRunning():
            self.wait(2500)
