"""Lifecycle and telemetry tests for the synchronized tracking worker."""
from __future__ import annotations

import time

from vectra.backend.synchronization import FramePacket
from vectra.pose.worker import PoseTrackingWorker


class FakeEstimator:
    name = "Fake"

    def __init__(self, fail_load: bool = False):
        self.fail_load = fail_load
        self.closed = False

    def load(self):
        if self.fail_load:
            raise RuntimeError("missing test model")

    def close(self):
        self.closed = True


class FakeEngine:
    projections = {"front": object(), "side": object()}

    def __init__(self, estimator):
        self.estimator = estimator
        self.received = None

    def process_frames(self, frames):
        self.received = frames
        return {"joints_3d": {"nose": [0.0, 0.0, 1.0]}, "fbt": {"head": [0, 1, 0]}}


def test_worker_processes_timestamped_pair_and_closes_estimator(qtbot):
    estimator = FakeEstimator()
    engine = FakeEngine(estimator)
    worker = PoseTrackingWorker(engine, interval_ms=2)
    timestamp = time.monotonic_ns()
    worker.submit_packet(FramePacket("front", "frame-a", timestamp, 1))
    worker.submit_packet(FramePacket("side", "frame-b", timestamp + 1_000_000, 1))

    with qtbot.waitSignal(worker.pose_ready, timeout=2000) as signal:
        worker.start()
    result = signal.args[0]
    worker.stop()
    assert worker.wait(2000)
    assert result["processed_sets"] == 1
    assert result["camera_frame_skew_ms"] == 1.0
    assert engine.received == {"front": "frame-a", "side": "frame-b"}
    assert estimator.closed


def test_worker_reports_load_failure_and_releases_estimator(qtbot):
    estimator = FakeEstimator(fail_load=True)
    worker = PoseTrackingWorker(FakeEngine(estimator))
    with qtbot.waitSignal(worker.error_occurred, timeout=2000) as signal:
        worker.start()
    assert "missing test model" in signal.args[0]
    assert worker.wait(2000)
    assert estimator.closed
