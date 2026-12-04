"""Calibration-free pose inference across independent camera views."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal


class UncalibratedCameraPoseWorker(QThread):
    """Run 2D pose inference independently on each camera's newest frame."""

    pose_ready = Signal(object)
    status_changed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, estimator, parent=None, interval_ms: int = 5) -> None:
        super().__init__(parent)
        self.estimator = estimator
        self.interval_ms = max(1, int(interval_ms))
        self._lock = threading.Lock()
        self._latest: dict[str, tuple[object, int]] = {}
        self._sequence: dict[str, int] = {}
        self._processed: dict[str, int] = {}
        self._running = threading.Event()
        self._running.set()

    def submit_frame(self, camera_id: str, frame) -> None:
        """Replace the pending frame for a camera; never build an inference backlog."""
        with self._lock:
            sequence = self._sequence.get(camera_id, 0) + 1
            self._sequence[camera_id] = sequence
            self._latest[camera_id] = (frame.copy(), sequence)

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
        processed_sequences: dict[str, int] = {}
        last_report = time.monotonic()
        while self._running.is_set():
            with self._lock:
                pending = [
                    (camera_id, frame, sequence)
                    for camera_id, (frame, sequence) in self._latest.items()
                    if processed_sequences.get(camera_id) != sequence
                ]
            if not pending:
                self.msleep(self.interval_ms)
                continue

            for camera_id, frame, sequence in pending:
                if not self._running.is_set():
                    break
                try:
                    started = time.perf_counter()
                    infer_for_stream = getattr(self.estimator, "infer_for_stream", None)
                    detections = (
                        infer_for_stream(frame, camera_id)
                        if callable(infer_for_stream)
                        else self.estimator.infer(frame)
                    )
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    best = max(
                        detections,
                        key=lambda item: float(getattr(item, "confidence", 0.0)),
                        default=None,
                    )
                    processed_sequences[camera_id] = sequence
                    self._processed[camera_id] = self._processed.get(camera_id, 0) + 1
                    self.pose_ready.emit({
                        "camera_id": camera_id,
                        "keypoints": None if best is None else best.keypoints,
                        "bbox": None if best is None else best.bbox,
                        "confidence": 0.0 if best is None else float(best.confidence),
                        "person_id": None if best is None else int(best.person_id),
                        "inference_ms": elapsed_ms,
                        "frame_size": (int(frame.shape[1]), int(frame.shape[0])),
                        "sequence": sequence,
                    })
                except Exception as error:
                    self.error_occurred.emit(
                        f"Uncalibrated pose inference failed for {camera_id}: {error}"
                    )
                    processed_sequences[camera_id] = sequence

            now = time.monotonic()
            if now - last_report >= 1.0:
                totals = ", ".join(
                    f"{camera_id}={count} frames"
                    for camera_id, count in sorted(self._processed.items())
                ) or "no frames processed"
                self.status_changed.emit(
                    f"Uncalibrated multi-camera 2D pose active · {totals}"
                )
                last_report = now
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
