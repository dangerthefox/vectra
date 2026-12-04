"""YOLO Pose ONNX adapter accelerated with ONNX Runtime DirectML."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from vectra.pose.estimator import PoseResult
from vectra.pose.model_assets import ensure_yolo11n_pose


class DirectMLPoseEstimator:
    """Run an exported YOLO-Pose ONNX model using DirectML or CPU fallback."""

    name = "YOLO Pose (ONNX / DirectML)"

    def __init__(
        self,
        model: str | Path,
        device_id: int = 0,
        confidence: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        allow_cpu_fallback: bool = True,
    ) -> None:
        self.model_path = Path(model).expanduser()
        self.device_id = max(0, int(device_id))
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        self.input_size = int(input_size)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.session = None
        self.provider = "Not loaded"
        self.last_inference_ms = 0.0
        self._input_name: str | None = None

    def load(self) -> None:
        if not self.model_path.is_file():
            if self.model_path.name != "yolo11n-pose.onnx":
                raise RuntimeError(f"Custom YOLO Pose ONNX model is missing: {self.model_path}")
            weights = ensure_yolo11n_pose(self.model_path.with_name("yolo11n-pose.pt"))
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError(
                    "DirectML model preparation needs Ultralytics. Install Vectra with "
                    "python -m pip install -e '.[directml]'."
                ) from error
            try:
                exported = YOLO(str(weights)).export(
                    format="onnx", imgsz=self.input_size, opset=17,
                    simplify=False, dynamic=False
                )
                exported_path = Path(exported) if exported else weights.with_suffix(".onnx")
                if not exported_path.is_file():
                    exported_path = weights.with_suffix(".onnx")
                if not exported_path.is_file():
                    raise RuntimeError("Ultralytics export did not produce an ONNX file.")
                if exported_path.resolve() != self.model_path.resolve():
                    import shutil
                    self.model_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(exported_path, self.model_path)
            except Exception as error:
                raise RuntimeError(
                    f"Could not prepare the DirectML ONNX model from {weights}: {error}"
                ) from error
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError(
                "DirectML pose support is not installed. On Windows x64 run: "
                "python -m pip install -e '.[directml]'"
            ) from error

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        available = ort.get_available_providers()
        providers: list = []
        if "DmlExecutionProvider" in available:
            providers.append(("DmlExecutionProvider", {"device_id": str(self.device_id)}))
        elif not self.allow_cpu_fallback:
            raise RuntimeError(
                "ONNX Runtime DirectML provider is unavailable. Install "
                "onnxruntime-directml in the active Vectra Python environment."
            )
        if self.allow_cpu_fallback or not providers:
            providers.append("CPUExecutionProvider")

        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=options, providers=providers
            )
        except Exception as error:
            if not self.allow_cpu_fallback or providers == ["CPUExecutionProvider"]:
                raise RuntimeError(
                    f"Could not load the ONNX pose model with providers {providers}: {error}"
                ) from error
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        active = self.session.get_providers()
        self.provider = active[0] if active else "Unknown provider"
        self._input_name = self.session.get_inputs()[0].name

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        height, width = frame.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_w = int(round(width * scale))
        resized_h = int(round(height * scale))
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_size - resized_w) / 2.0
        pad_y = (self.input_size - resized_h) / 2.0
        left, top = int(round(pad_x - 0.1)), int(round(pad_y - 0.1))
        right = self.input_size - resized_w - left
        bottom = self.input_size - resized_h - top
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        tensor = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(tensor), scale, float(left), float(top)

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        if self.session is None:
            self.load()
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            return []
        tensor, scale, pad_x, pad_y = self._preprocess(frame)
        started = time.perf_counter()
        outputs = self.session.run(None, {self._input_name: tensor})
        self.last_inference_ms = (time.perf_counter() - started) * 1000.0
        if not outputs:
            return []
        prediction = np.asarray(outputs[0])
        if prediction.ndim == 3:
            prediction = prediction[0]
        if prediction.ndim != 2:
            raise RuntimeError(f"Unsupported YOLO Pose ONNX output shape: {prediction.shape}")
        # Ultralytics exports [1, 56, N]; accept [1, N, 56] as well.
        if prediction.shape[0] >= 56 and (
            prediction.shape[1] < 56 or prediction.shape[0] < prediction.shape[1]
        ):
            prediction = prediction.T
        if prediction.shape[1] < 56:
            raise RuntimeError(
                f"Expected at least 56 YOLO Pose output values per detection; "
                f"received shape {prediction.shape}."
            )

        scores = prediction[:, 4]
        selected = np.flatnonzero(scores >= self.confidence)
        if selected.size == 0:
            return []
        rows = prediction[selected]
        cx, cy, box_w, box_h = (rows[:, i] for i in range(4))
        boxes = np.column_stack((cx - box_w / 2, cy - box_h / 2, box_w, box_h))
        nms = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores[selected].astype(float).tolist(),
            self.confidence, self.iou_threshold
        )
        indices = np.asarray(nms).reshape(-1).astype(int) if len(nms) else np.empty(0, dtype=int)
        height, width = frame.shape[:2]
        detections: list[PoseResult] = []
        for person_id, row_index in enumerate(indices):
            row = rows[row_index]
            x1 = max(0.0, (float(row[0]) - float(row[2]) / 2 - pad_x) / scale)
            y1 = max(0.0, (float(row[1]) - float(row[3]) / 2 - pad_y) / scale)
            x2 = min(float(width - 1), (float(row[0]) + float(row[2]) / 2 - pad_x) / scale)
            y2 = min(float(height - 1), (float(row[1]) + float(row[3]) / 2 - pad_y) / scale)
            keypoints = row[5:56].reshape(17, 3).astype(np.float64, copy=True)
            keypoints[:, 0] = (keypoints[:, 0] - pad_x) / scale
            keypoints[:, 1] = (keypoints[:, 1] - pad_y) / scale
            keypoints[:, 0] = np.clip(keypoints[:, 0], 0, width - 1)
            keypoints[:, 1] = np.clip(keypoints[:, 1], 0, height - 1)
            keypoints[:, 2] = np.clip(keypoints[:, 2], 0, 1)
            detections.append(
                PoseResult(
                    keypoints=keypoints,
                    confidence=float(scores[selected[row_index]]),
                    person_id=person_id,
                    bbox=(x1, y1, x2, y2),
                )
            )
        return detections

    def close(self) -> None:
        self.session = None
        self._input_name = None
