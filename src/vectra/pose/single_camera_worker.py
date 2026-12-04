"""Uncalibrated single-camera pose inference for image-space tracking previews."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal


class SingleCameraPoseWorker(QThread):
    """Infer pose from the newest frame of one camera without camera calibration."""

    pose_ready = Signal(object)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, estimator, parent=None, interval_ms: int = 10) -> None:
        super().__init__(parent)
        self.estimator = estimator
        self.interval_ms = max(1, int(interval_ms))
        self._lock = threading.Lock()
        self._latest_frame = None
        self._sequence = 0
        self._processed = 0
        self._running = threading.Event()
        self._running.set()

    def submit_frame(self, frame) -> None:
        """Keep only the newest frame so inference cannot build a latency backlog."""
        with self._lock:
            self._latest_frame = frame.copy()
            self._sequence += 1

    def run(self) -> None:
        name = getattr(self.estimator, "name", type(self.estimator).__name__)
        self.status_changed.emit(f"Loading uncalibrated pose detector · {name}…")
        try:
            self.estimator.load()
        except Exception as error:
            self.error_occurred.emit(f"Pose detector failed to load: {error}")
            self._close_estimator()
            return

        self.status_changed.emit(
            f"Uncalibrated detector ready · {name} · waiting for camera frames"
        )
        last_sequence = 0
        last_report = time.monotonic()
        while self._running.is_set():
            with self._lock:
                frame = self._latest_frame
                sequence = self._sequence
            if frame is not None and sequence != last_sequence:
                last_sequence = sequence
                try:
                    started = time.perf_counter()
                    detections = self.estimator.infer(frame)
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    best = max(
                        detections,
                        key=lambda item: float(getattr(item, "confidence", 0.0)),
                        default=None,
                    )
                    self._processed += 1
                    if best is not None:
                        self.pose_ready.emit({
                            "keypoints": best.keypoints,
                            "confidence": float(getattr(best, "confidence", 0.0)),
                            "inference_ms": elapsed_ms,
                            "sequence": sequence,
                            "frame_size": (int(frame.shape[1]), int(frame.shape[0])),
                        })
                    else:
                        self.pose_ready.emit({
                            "keypoints": None,
                            "confidence": 0.0,
                            "inference_ms": elapsed_ms,
                            "sequence": sequence,
                            "frame_size": (int(frame.shape[1]), int(frame.shape[0])),
                        })
                    now = time.monotonic()
                    if now - last_report >= 1.0:
                        self.status_changed.emit(
                            f"Uncalibrated camera pose active · frames={self._processed} · "
                            f"inference={elapsed_ms:.1f} ms"
                        )
                        last_report = now
                except Exception as error:
                    self.error_occurred.emit(f"Uncalibrated pose inference failed: {error}")
                    self.msleep(250)
                    continue
            self.msleep(self.interval_ms)
        self._close_estimator()

    def _close_estimator(self) -> None:
        close = getattr(self.estimator, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:
                self.error_occurred.emit(f"Pose detector cleanup failed: {error}")

    def stop(self) -> None:
        self._running.clear()
