from __future__ import annotations

import numpy as np
from PySide6.QtCore import QCoreApplication

from vectra.pose.estimator import PoseResult
from vectra.pose.uncalibrated_worker import UncalibratedCameraPoseWorker


class FakeEstimator:
    name = "test pose detector"

    def __init__(self):
        self.loaded = False
        self.closed = False
        self.calls = []

    def load(self):
        self.loaded = True

    def infer(self, frame):
        self.calls.append(frame.shape)
        points = np.zeros((17, 3), dtype=np.float32)
        points[:, 0] = frame.shape[1] / 2
        points[:, 1] = frame.shape[0] / 2
        points[:, 2] = 0.9
        return [PoseResult(points, 0.9, 3, (10.0, 20.0, 100.0, 200.0))]

    def close(self):
        self.closed = True


def test_uncalibrated_worker_processes_each_camera_without_calibration(qtbot):
    app = QCoreApplication.instance() or QCoreApplication([])
    estimator = FakeEstimator()
    worker = UncalibratedCameraPoseWorker(estimator)
    received = []
    worker.pose_ready.connect(received.append)

    worker.start()
    try:
        with qtbot.waitSignal(worker.pose_ready, timeout=3000):
            worker.submit_frame("usb:0", np.zeros((480, 640, 3), dtype=np.uint8))
        with qtbot.waitSignal(worker.pose_ready, timeout=3000):
            worker.submit_frame("network:front", np.zeros((720, 1280, 3), dtype=np.uint8))

        assert estimator.loaded
        assert {item["camera_id"] for item in received} == {"usb:0", "network:front"}
        assert all(item["keypoints"].shape == (17, 3) for item in received)
        assert all(item["bbox"] == (10.0, 20.0, 100.0, 200.0) for item in received)
        assert all(item["confidence"] == 0.9 for item in received)
    finally:
        worker.stop()
        worker.wait(3000)

    assert estimator.closed
    assert len(estimator.calls) >= 2
