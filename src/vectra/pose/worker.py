"""Background synchronized multi-camera pose inference worker."""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QThread, Signal

from vectra.backend.synchronization import FramePacket, FrameSynchronizer
from vectra.pose.multicam import MultiCameraPoseEngine


class PoseTrackingWorker(QThread):
    """Run inference only on fresh, timestamp-aligned frames from every camera."""

    pose_ready = Signal(object)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(
        self,
        engine: MultiCameraPoseEngine,
        parent=None,
        interval_ms: int = 20,
        max_camera_skew_ms: float = 100.0,
    ):
        super().__init__(parent)
        self.engine = engine
        self.interval_ms = max(5, int(interval_ms))
        self._lock = threading.Lock()
        self._synchronizer = FrameSynchronizer(
            tuple(engine.projections), max_skew_ms=max_camera_skew_ms
        )
        self._frame_counts = {camera_id: 0 for camera_id in engine.projections}
        self._last_received = {}
        self._running = threading.Event()
        self._running.set()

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

    def run(self) -> None:
        engine_name = getattr(self.engine.estimator, "name", type(self.engine.estimator).__name__)
        self.status_changed.emit(f"Loading pose engine · {engine_name}…")
        try:
            self.engine.estimator.load()
        except Exception as error:
            self.error_occurred.emit(f"{engine_name} failed to load: {error}")
            close = getattr(self.engine.estimator, "close", None)
            if callable(close):
                close()
            return

        self.status_changed.emit(f"Pose engine ready · {engine_name} · synchronizing cameras")
        last_report = 0.0
        while self._running.is_set():
            now_ns = time.monotonic_ns()
            with self._lock:
                synchronized = self._synchronizer.pop_synchronized(now_ns)
                counts = dict(self._frame_counts)
                last_received = dict(self._last_received)
                queue_stats = self._synchronizer.stats()

            now = time.monotonic()
            if now - last_report >= 1.0:
                states = []
                for camera_id in self.engine.projections:
                    timestamp = last_received.get(camera_id)
                    age = "never" if timestamp is None else f"{(now_ns-timestamp)/1e9:.2f}s"
                    states.append(
                        f"{camera_id}: {counts.get(camera_id, 0)} frames, "
                        f"last={age}, queued={queue_stats.get(camera_id, 0)}"
                    )
                if synchronized is None:
                    self.status_changed.emit(
                        f"Waiting for synchronized frames (max skew "
                        f"{self._synchronizer.max_skew_ns / 1e6:.0f}ms) · "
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
                    result = self.engine.process_frames(frames)
                    result["timestamp"] = time.monotonic()
                    result["camera_frame_skew_ms"] = round(skew_ms, 2)
                    result["camera_frame_sequences"] = {
                        camera_id: packet.sequence
                        for camera_id, packet in synchronized.items()
                    }
                    self.pose_ready.emit(result)
                    self.status_changed.emit(
                        f"Processed synchronized set · {len(result['joints_3d'])} "
                        f"3D joints · skew {skew_ms:.1f}ms"
                    )
                except Exception as error:
                    self.error_occurred.emit(f"Pose inference/reconstruction failed: {error}")
                    self.msleep(100)
            self.msleep(self.interval_ms)

        close = getattr(self.engine.estimator, "close", None)
        if callable(close):
            close()

    def stop(self) -> None:
        self._running.clear()
        if self.isRunning():
            self.wait(15000)
