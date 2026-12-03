"""OpenPose BODY_25 adapter for Vectra's canonical COCO-17 pose interface.

OpenPose's Python bindings are built with OpenPose itself and are not a pip
package. Set OPENPOSE_ROOT to an OpenPose checkout/build directory that has
BUILD_PYTHON enabled and contains the BODY_25 model files.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from vectra.pose.estimator import PoseResult
from vectra.pose.model_assets import ensure_openpose_body25


# OpenPose BODY_25 -> COCO-17 order used by Vectra's existing triangulator.
# COCO: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
BODY25_TO_COCO17 = (0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11)


class OpenPoseEstimator:
    """Run OpenPose BODY_25 on frames and adapt detections to COCO-17.

    The adapter intentionally uses OpenPose's Python API rather than spawning
    OpenPoseDemo.exe for every frame. One WrapperPython instance is reused for
    all camera frames by Vectra's inference worker.
    """

    name = "OpenPose BODY_25"

    def __init__(
        self,
        root: str | Path | None = None,
        python_path: str | Path | None = None,
        model_folder: str | Path | None = None,
        net_resolution: str = "-1x368",
        confidence_threshold: float = 0.05,
        max_people: int = -1,
    ) -> None:
        configured_root = os.environ.get("OPENPOSE_ROOT")
        self.root = Path(configured_root or root or "openpose").expanduser().resolve()
        configured_python = os.environ.get("OPENPOSE_PYTHON_PATH")
        self.python_path = Path(configured_python or python_path or self.root / "build/python/openpose/Release")
        configured_models = os.environ.get("OPENPOSE_MODEL_FOLDER")
        self.model_folder = Path(configured_models or model_folder or self.root / "models")
        self.net_resolution = net_resolution
        self.confidence_threshold = float(confidence_threshold)
        self.max_people = int(max_people)
        self._op: Any = None
        self._wrapper: Any = None
        self._dll_handles: list[Any] = []

    def _prepare_import_paths(self) -> None:
        if not self.python_path.is_dir():
            raise RuntimeError(
                "OpenPose Python bindings were not found. Build OpenPose with "
                "BUILD_PYTHON=ON, then set OPENPOSE_PYTHON_PATH to its "
                f"Python binding folder. Expected: {self.python_path}"
            )
        python_path = str(self.python_path)
        if python_path not in sys.path:
            sys.path.insert(0, python_path)

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            candidates = (
                self.root / "build/x64/Release",
                self.root / "build/bin",
                self.root / "x64/Release",
                self.root / "bin",
            )
            for directory in candidates:
                if directory.is_dir():
                    self._dll_handles.append(os.add_dll_directory(str(directory)))

    def load(self) -> None:
        """Load the native binding and initialize the BODY_25 network."""
        model_file = self.model_folder / "pose/body_25/pose_iter_584000.caffemodel"
        if not model_file.is_file():
            try:
                ensure_openpose_body25(self.model_folder)
            except RuntimeError as error:
                raise RuntimeError(
                    f"OpenPose BODY_25 model download failed. Expected {model_file}. {error}"
                ) from error
        self._prepare_import_paths()
        try:
            try:
                self._op = importlib.import_module("pyopenpose")
            except ImportError:
                self._op = importlib.import_module("openpose.pyopenpose")
        except ImportError as error:
            raise RuntimeError(
                "Could not import pyopenpose. The OpenPose Python API must be "
                "built for this exact Python interpreter (including its "
                "version/architecture); enable BUILD_PYTHON=ON and check "
                "OPENPOSE_PYTHON_PATH and the OpenPose DLL folders."
            ) from error

        params = {
            "model_folder": str(self.model_folder),
            "model_pose": "BODY_25",
            "net_resolution": self.net_resolution,
            "render_pose": 0,
            "display": 0,
            "number_people_max": self.max_people,
        }
        try:
            self._wrapper = self._op.WrapperPython(
                self._op.ThreadManagerMode.Synchronous
            )
        except (AttributeError, TypeError):
            self._wrapper = self._op.WrapperPython()
        self._wrapper.configure(params)
        self._wrapper.start()

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        """Return every detected person, mapped to Vectra's COCO-17 layout."""
        if self._wrapper is None:
            self.load()
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("OpenPose expects an 8-bit grayscale or BGR image.")
        image = np.ascontiguousarray(frame, dtype=np.uint8)
        datum = self._op.Datum()
        datum.cvInputData = image
        self._wrapper.emplaceAndPop(self._op.VectorDatum([datum]))
        keypoints = datum.poseKeypoints
        if keypoints is None:
            return []
        body25 = np.asarray(keypoints, dtype=np.float32)
        if body25.size == 0:
            return []
        if body25.ndim != 3 or body25.shape[1] != 25 or body25.shape[2] < 3:
            raise RuntimeError(
                "OpenPose returned an unexpected poseKeypoints shape; "
                f"expected (people, 25, 3), got {body25.shape}."
            )

        detections: list[PoseResult] = []
        for person_index, points in enumerate(body25):
            coco = points[np.asarray(BODY25_TO_COCO17), :3].copy()
            visible = coco[:, 2] >= self.confidence_threshold
            if not np.any(visible):
                continue
            confidence = float(np.mean(coco[visible, 2]))
            xy = coco[visible, :2]
            bbox = (
                float(np.min(xy[:, 0])),
                float(np.min(xy[:, 1])),
                float(np.max(xy[:, 0])),
                float(np.max(xy[:, 1])),
            )
            detections.append(
                PoseResult(coco, confidence, person_index, bbox)
            )
        return detections

    def close(self) -> None:
        """Release OpenPose worker resources and Windows DLL directory handles."""
        if self._wrapper is not None:
            stop = getattr(self._wrapper, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    # A partially initialized native wrapper may not be stoppable.
                    pass
            self._wrapper = None
        self._op = None
        for handle in self._dll_handles:
            handle.close()
        self._dll_handles.clear()
