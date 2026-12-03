"""Tests for the switchable pose-engine registry and adapters."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from vectra.pose.directml import DirectMLPoseEstimator
from vectra.pose.estimator import PoseEstimator
from vectra.pose.mediapipe import MEDIAPIPE_TO_COCO17, MediaPipePoseEstimator
from vectra.pose.registry import POSE_ENGINES, create_pose_estimator
from vectra.pose.rtmpose import RTMPoseEstimator


def test_registry_exposes_all_five_engines():
    assert set(POSE_ENGINES) == {"openpose", "mediapipe", "rtmpose", "yolo", "directml"}


def test_registry_creates_yolo_without_loading_optional_package(tmp_path):
    estimator = create_pose_estimator("yolo", models_dir=tmp_path)
    assert isinstance(estimator, PoseEstimator)
    assert estimator.model_name.endswith("yolo11n-pose.pt")


def test_registry_creates_directml_without_loading_onnxruntime(tmp_path):
    estimator = create_pose_estimator("directml", models_dir=tmp_path, directml_device_id=1)
    assert isinstance(estimator, DirectMLPoseEstimator)
    assert estimator.model_path == tmp_path / "yolo11n-pose.onnx"
    assert estimator.device_id == 1


def test_registry_rejects_unknown_engine(tmp_path):
    with pytest.raises(ValueError, match="Unknown pose engine"):
        create_pose_estimator("unknown", models_dir=tmp_path)


def test_mediapipe_mapping_has_unique_17_coco_landmarks():
    assert len(MEDIAPIPE_TO_COCO17) == 17
    assert len(set(MEDIAPIPE_TO_COCO17)) == 17
    assert MEDIAPIPE_TO_COCO17[0] == 0
    assert MEDIAPIPE_TO_COCO17[5:7] == (11, 12)


def test_rtmpose_adapter_converts_mmpose_coco_output(monkeypatch):
    class FakeInferencer:
        def __init__(self, pose2d, pose2d_weights=None):
            assert pose2d == "rtmpose-m_8xb256-420e_coco-256x192"
            assert pose2d_weights == "cached-rtmpose.pth"

        def __call__(self, _frame, return_vis=False):
            yield {"predictions": [[{
                "keypoints": [[float(i), float(i + 1)] for i in range(17)],
                "keypoint_scores": [0.9] * 17,
            }]]}

    apis = types.ModuleType("mmpose.apis")
    apis.MMPoseInferencer = FakeInferencer
    monkeypatch.setattr("vectra.pose.rtmpose.ensure_rtmpose_m", lambda _folder: __import__("pathlib").Path("cached-rtmpose.pth"))
    package = types.ModuleType("mmpose")
    package.apis = apis
    monkeypatch.setitem(sys.modules, "mmpose", package)
    monkeypatch.setitem(sys.modules, "mmpose.apis", apis)

    estimator = RTMPoseEstimator()
    detections = estimator.infer(np.zeros((480, 640, 3), dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].keypoints.shape == (17, 3)
    assert np.allclose(detections[0].keypoints[0], [0, 1, 0.9])


def test_mediapipe_model_download_failure_is_reported(tmp_path, monkeypatch):
    def fail_download(_path):
        raise RuntimeError("network unavailable")

    monkeypatch.setattr("vectra.pose.mediapipe.ensure_mediapipe_full", fail_download)
    estimator = MediaPipePoseEstimator(tmp_path / "missing.task")
    with pytest.raises(RuntimeError, match="download failed"):
        estimator.load()



def test_mediapipe_uses_video_mode_and_monotonic_timestamps(tmp_path, monkeypatch):
    from types import SimpleNamespace

    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    created = {}
    landmarks = [
        SimpleNamespace(x=0.1, y=0.2, visibility=0.9, presence=0.95)
        for _ in range(33)
    ]

    class FakeLandmarker:
        def __init__(self):
            self.timestamps = []

        def detect_for_video(self, _image, timestamp_ms):
            self.timestamps.append(timestamp_ms)
            return SimpleNamespace(pose_landmarks=[landmarks])

        def close(self):
            pass

    landmarker = FakeLandmarker()

    class FakePoseLandmarker:
        @staticmethod
        def create_from_options(options):
            created["options"] = options
            return landmarker

    vision = types.ModuleType("mediapipe.tasks.python.vision")
    vision.RunningMode = SimpleNamespace(VIDEO="VIDEO")
    vision.PoseLandmarkerOptions = lambda **kwargs: kwargs
    vision.PoseLandmarker = FakePoseLandmarker
    python_api = types.ModuleType("mediapipe.tasks.python")
    python_api.BaseOptions = lambda **kwargs: kwargs
    python_api.vision = vision
    tasks = types.ModuleType("mediapipe.tasks")
    tasks.python = python_api
    mp = types.ModuleType("mediapipe")
    mp.ImageFormat = SimpleNamespace(SRGB="SRGB")
    mp.Image = lambda **kwargs: kwargs
    mp.tasks = tasks
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", python_api)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", vision)

    estimator = MediaPipePoseEstimator(model)
    estimator.load()
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    assert len(estimator.infer(frame)) == 1
    assert len(estimator.infer(frame)) == 1
    assert created["options"]["running_mode"] == "VIDEO"
    assert landmarker.timestamps[1] > landmarker.timestamps[0]
    estimator.close()
