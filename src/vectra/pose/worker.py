"""Background synchronized multi-camera pose inference worker."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal

from vectra.backend.synchronization import FramePacket, FrameSynchronizer
from vectra.pose.multicam import MultiCameraPoseEngine


class PoseTrackingWorker(QThread):
    """Run inference on fresh synchronized frames and publish actionable telemetry."""

    pose_ready = Signal(object)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(
        self,
        engine: MultiCameraPoseEngine,
        parent=None,
        interval_ms: int = 8,
        max_camera_skew_ms: float = 100.0,
    ):
        super().__init__(parent)
        self.engine = engine
        self.interval_ms = max(1, int(interval_ms))
        self._lock = threading.Lock()
        self._synchronizer = FrameSynchronizer(
            tuple(engine.projections), max_skew_ms=max_camera_skew_ms
        )
        self._frame_counts = {camera_id: 0 for camera_id in engine.projections}
        self._last_received: dict[str, int] = {}
        self._running = threading.Event()
        self._running.set()
        self._processed_sets = 0
        self._consecutive_errors = 0
        self._last_inference_ms = 0.0

    def submit_packet(
        self, packet: FramePacket, camera_id: str | None = None
    ) -> None:
        """Accept a packet and map its capture source to the calibration camera ID."""
        target_id = packet.camera_id if camera_id is None else camera_id
        if target_id != packet.camera_id:
            packet = FramePacket(
                target_id, packet.frame, packet.timestamp_ns, packet.sequence
            )
        with self._lock:
            self._synchronizer.push(packet)
            self._frame_counts[packet.camera_id] = (
                self._frame_counts.get(packet.camera_id, 0) + 1
            )
            self._last_received[packet.camera_id] = packet.timestamp_ns

    def submit_frame(
        self, camera_id: str, frame, timestamp_ns: int | None = None
    ) -> None:
        """Compatibility entry point for tests and non-camera frame producers."""
        with self._lock:
            sequence = self._frame_counts.get(camera_id, 0) + 1
            packet = FramePacket(
                camera_id,
                frame,
                time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns),
                sequence,
            )
            self._synchronizer.push(packet)
            self._frame_counts[camera_id] = sequence
            self._last_received[camera_id] = packet.timestamp_ns

    def _close_estimator(self) -> None:
        close = getattr(self.engine.estimator, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:
                self.error_occurred.emit(f"Pose engine cleanup failed: {error}")

    def run(self) -> None:
        engine_name = getattr(
            self.engine.estimator, "name", type(self.engine.estimator).__name__
        )
        self.status_changed.emit(f"Loading pose engine · {engine_name}…")
        try:
            self.engine.estimator.load()
        except Exception as error:
            self.error_occurred.emit(f"{engine_name} failed to load: {error}")
            self._close_estimator()
            return

        self.status_changed.emit(
            f"Pose engine ready · {engine_name} · waiting for synchronized camera frames"
        )
        last_report = 0.0
        last_success = 0.0
        while self._running.is_set():
            now_ns = time.monotonic_ns()
            with self._lock:
                synchronized = self._synchronizer.pop_synchronized(now_ns)
                counts = dict(self._frame_counts)
                last_received = dict(self._last_received)
                sync_diagnostics = self._synchronizer.diagnostics(now_ns)

            now = time.monotonic()
            if synchronized is None and now - last_report >= 1.0:
                states = []
                for camera_id in self.engine.projections:
                    timestamp = last_received.get(camera_id)
                    age = (
                        "never" if timestamp is None
                        else f"{max(0.0, (now_ns - timestamp) / 1e9):.2f}s"
                    )
                    states.append(
                        f"{camera_id}: {counts.get(camera_id, 0)} frames, "
                        f"last={age}, queued={sync_diagnostics['queued'].get(camera_id, 0)}, "
                        f"overflow={sync_diagnostics['dropped_overflow'].get(camera_id, 0)}, "
                        f"stale={sync_diagnostics['dropped_stale'].get(camera_id, 0)}"
                    )
                self.status_changed.emit(
                    f"Waiting for synchronized frames · "
                    f"paired={sync_diagnostics['paired_sets']} · "
                    f"skew drops={sync_diagnostics['dropped_skew']} · "
                    + "; ".join(states)
                )
                last_report = now

            if synchronized is not None:
                frames = {
                    camera_id: packet.frame
                    for camera_id, packet in synchronized.items()
                }
                timestamps = [packet.timestamp_ns for packet in synchronized.values()]
                skew_ms = (max(timestamps) - min(timestamps)) / 1e6
                try:
                    started = time.perf_counter()
                    result = self.engine.process_frames(frames)
                    self._last_inference_ms = (time.perf_counter() - started) * 1000.0
                    self._processed_sets += 1
                    self._consecutive_errors = 0
                    result["timestamp"] = time.monotonic()
                    result["camera_frame_skew_ms"] = round(skew_ms, 2)
                    result["camera_frame_skew_semantics"] = (
                        "PC frame-read-return timestamp difference; not sensor capture-time sync"
                    )
                    result["camera_frame_queue_age_ms"] = {
                        camera_id: round(max(0, now_ns - packet.timestamp_ns) / 1e6, 2)
                        for camera_id, packet in synchronized.items()
                    }
                    result["camera_frame_sequences"] = {
                        camera_id: packet.sequence
                        for camera_id, packet in synchronized.items()
                    }
                    result["synchronization_diagnostics"] = sync_diagnostics
                    result["processed_sets"] = self._processed_sets
                    result["worker_inference_ms"] = round(self._last_inference_ms, 2)
                    self.pose_ready.emit(result)
                    if now - last_success >= 1.0:
                        self.status_changed.emit(
                            f"Tracking active · sets={self._processed_sets} · "
                            f"3D joints={len(result.get('joints_3d', {}))} · "
                            f"FBT={len(result.get('fbt', {}))} · "
                            f"worker={self._last_inference_ms:.1f}ms · "
                            f"skew={skew_ms:.1f}ms"
                        )
                        last_success = now
                except Exception as error:
                    self._consecutive_errors += 1
                    if self._consecutive_errors == 1 or self._consecutive_errors % 10 == 0:
                        self.error_occurred.emit(
                            f"Pose processing error "
                            f"(consecutive={self._consecutive_errors}): {error}"
                        )
                    if now - last_report >= 1.0:
                        self.status_changed.emit(
                            f"Pose processing unhealthy · consecutive errors="
                            f"{self._consecutive_errors} · frames="
                            f"{sync_diagnostics['paired_sets']}"
                        )
                        last_report = now
            self.msleep(self.interval_ms)

        self._close_estimator()

    def stop(self) -> None:
        """Request a clean stop; the finished signal owns worker teardown."""
        self._running.clear()
