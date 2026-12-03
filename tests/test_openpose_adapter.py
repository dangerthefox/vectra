"""Tests for the OpenPose BODY_25 adapter without native OpenPose binaries."""
from __future__ import annotations

import sys
import types

import numpy as np

from vectra.pose.openpose import BODY25_TO_COCO17, OpenPoseEstimator


class FakeDatum:
    def __init__(self):
        self.cvInputData = None
        self.poseKeypoints = None


class FakeWrapper:
    def __init__(self, *_args):
        self.params = None
        self.started = False

    def configure(self, params):
        self.params = params

    def start(self):
        self.started = True

    def emplaceAndPop(self, data):
        data[0].poseKeypoints = np.zeros((1, 25, 3), dtype=np.float32)
        for index in range(25):
            data[0].poseKeypoints[0, index] = (index * 10, index * 5, 0.9)

    def stop(self):
        pass


def test_body25_mapping_has_all_coco_joints():
    assert len(BODY25_TO_COCO17) == 17
    assert len(set(BODY25_TO_COCO17)) == 17
    assert BODY25_TO_COCO17 == (0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11)


def test_openpose_adapter_maps_body25_to_coco17(tmp_path, monkeypatch):
    python_path = tmp_path / "python"
    python_path.mkdir()
    model_file = tmp_path / "models/pose/body_25/pose_iter_584000.caffemodel"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"test model")

    fake_module = types.ModuleType("pyopenpose")
    fake_module.WrapperPython = FakeWrapper
    fake_module.ThreadManagerMode = types.SimpleNamespace(Synchronous=object())
    fake_module.Datum = FakeDatum
    fake_module.VectorDatum = list
    monkeypatch.setitem(sys.modules, "pyopenpose", fake_module)

    estimator = OpenPoseEstimator(
        root=tmp_path,
        python_path=python_path,
        model_folder=tmp_path / "models",
    )
    estimator.load()
    detections = estimator.infer(np.zeros((480, 640, 3), dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].keypoints.shape == (17, 3)
    assert detections[0].person_id == 0
    assert np.allclose(detections[0].keypoints[0], [0, 0, 0.9])
    assert np.allclose(detections[0].keypoints[1], [160, 80, 0.9])
    assert detections[0].bbox == (0.0, 0.0, 180.0, 90.0)
    estimator.close()


def test_openpose_downloads_weights_before_checking_python_bindings(tmp_path, monkeypatch):
    def fake_download(model_folder):
        target = model_folder / "pose/body_25/pose_iter_584000.caffemodel"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test-model")
        return target

    monkeypatch.setattr("vectra.pose.openpose.ensure_openpose_body25", fake_download)
    estimator = OpenPoseEstimator(
        root=tmp_path,
        python_path=tmp_path / "missing-python",
        model_folder=tmp_path / "models",
    )
    try:
        estimator.load()
    except RuntimeError as error:
        assert "OpenPose Python bindings were not found" in str(error)
        assert (tmp_path / "models/pose/body_25/pose_iter_584000.caffemodel").is_file()
    else:
        raise AssertionError("Missing Python bindings should fail with setup guidance")
