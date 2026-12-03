"""Tests for the ONNX Runtime DirectML pose adapter."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from vectra.pose.directml import DirectMLPoseEstimator
from vectra.pose.estimator import PoseResult


def _fake_onnxruntime(monkeypatch, output, providers=None):
    class FakeInput:
        name = "images"

    class FakeSession:
        def __init__(self, _path, sess_options=None, providers=None):
            self._providers = [
                item[0] if isinstance(item, tuple) else item for item in providers
            ]

        def get_inputs(self):
            return [FakeInput()]

        def get_providers(self):
            return self._providers

        def run(self, _outputs, feed):
            assert feed["images"].shape == (1, 3, 640, 640)
            return [output]

    module = types.ModuleType("onnxruntime")
    module.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL=1)
    module.SessionOptions = type(
        "SessionOptions", (), {"__init__": lambda self: None}
    )
    module.get_available_providers = lambda: providers or [
        "DmlExecutionProvider", "CPUExecutionProvider"
    ]
    module.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", module)


def test_directml_adapter_decodes_yolo_pose_output(tmp_path, monkeypatch):
    model = tmp_path / "pose.onnx"
    model.write_bytes(b"mock")
    output = np.zeros((1, 56, 1), dtype=np.float32)
    output[0, 0:4, 0] = [320, 320, 200, 300]
    output[0, 4, 0] = 0.95
    for joint in range(17):
        output[0, 5 + joint * 3:8 + joint * 3, 0] = [320, 320, 0.9]
    _fake_onnxruntime(monkeypatch, output)
    estimator = DirectMLPoseEstimator(model, input_size=640)
    estimator.load()
    result = estimator.infer(np.zeros((480, 640, 3), dtype=np.uint8))
    assert estimator.provider == "DmlExecutionProvider"
    assert len(result) == 1
    assert isinstance(result[0], PoseResult)
    assert result[0].keypoints.shape == (17, 3)
    assert np.allclose(result[0].keypoints[0], [320, 240, 0.9], atol=1.0)


def test_directml_adapter_supports_transposed_output(tmp_path, monkeypatch):
    model = tmp_path / "pose.onnx"
    model.write_bytes(b"mock")
    output = np.zeros((1, 1, 56), dtype=np.float32)
    output[0, 0, :5] = [320, 320, 200, 300, 0.95]
    output[0, 0, 5:] = np.tile([320, 320, 0.9], 17)
    _fake_onnxruntime(monkeypatch, output)
    estimator = DirectMLPoseEstimator(model)
    estimator.load()
    assert len(estimator.infer(np.zeros((480, 640, 3), dtype=np.uint8))) == 1


def test_directml_adapter_requires_model_file(tmp_path):
    estimator = DirectMLPoseEstimator(tmp_path / "missing.onnx")
    with pytest.raises(RuntimeError, match="model is missing"):
        estimator.load()


def test_directml_adapter_requires_provider_when_fallback_disabled(tmp_path, monkeypatch):
    model = tmp_path / "pose.onnx"
    model.write_bytes(b"mock")
    _fake_onnxruntime(monkeypatch, np.zeros((1, 56, 1)), providers=["CPUExecutionProvider"])
    estimator = DirectMLPoseEstimator(model, allow_cpu_fallback=False)
    with pytest.raises(RuntimeError, match="DirectML provider is unavailable"):
        estimator.load()
