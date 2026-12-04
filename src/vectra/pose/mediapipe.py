"""MediaPipe Tasks Pose Landmarker adapter normalized to COCO-17 pixels."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from vectra.pose.estimator import PoseResult
from vectra.pose.model_assets import ensure_mediapipe_full

# COCO-17 joint order mapped to MediaPipe Pose's 33 landmark indices.
MEDIAPIPE_TO_COCO17 = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


class MediaPipePoseEstimator:
    name = "MediaPipe Pose"

    def __init__(self, model_path: str | Path, confidence_threshold: float = 0.25,
                 max_people: int = 2) -> None:
        self.model_path = Path(model_path).expanduser()
        self.confidence_threshold = float(confidence_threshold)
        self.max_people = int(max_people)
        self._landmarkers = {}
        self._timestamps_ms = {}
        self._mp = None
        self._vision = None
        self._python = None

    def load(self) -> None:
        if not self.model_path.is_file():
            try:
                ensure_mediapipe_full(self.model_path)
            except RuntimeError as error:
                raise RuntimeError(
                    f"MediaPipe Pose Landmarker model download failed: {error}"
                ) from error
        try:
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError(
                "MediaPipe is not installed. Run: python -m pip install -e '.[mediapipe]'"
            ) from error
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._python = python
        self._vision = vision

    def _landmarker_for_stream(self, stream_id: str):
        if self._vision is None:
            self.load()
        key = str(stream_id)
        if key not in self._landmarkers:
            options = self._vision.PoseLandmarkerOptions(
                base_options=self._python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=self._vision.RunningMode.VIDEO,
                num_poses=self.max_people,
                min_pose_detection_confidence=self.confidence_threshold,
                min_pose_presence_confidence=self.confidence_threshold,
                min_tracking_confidence=self.confidence_threshold,
            )
            self._landmarkers[key] = self._vision.PoseLandmarker.create_from_options(options)
            self._timestamps_ms[key] = 0
        return self._landmarkers[key], key

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        return self.infer_for_stream(frame, "default")

    def infer_for_stream(self, frame: np.ndarray, stream_id: str) -> list[PoseResult]:
        landmarker, stream_key = self._landmarker_for_stream(stream_id)
        if frame is None or frame.size == 0:
            return []
        if frame.ndim == 2:
            frame = np.repeat(frame[:, :, None], 3, axis=2)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("MediaPipe expects an 8-bit grayscale or BGR image.")
        import cv2
        rgb = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_BGR2RGB)
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        timestamp_ms = max(
            self._timestamps_ms[stream_key] + 1,
            time.monotonic_ns() // 1_000_000,
        )
        self._timestamps_ms[stream_key] = timestamp_ms
        result = landmarker.detect_for_video(image, timestamp_ms)
        height, width = frame.shape[:2]
        detections = []
        for person_id, landmarks in enumerate(result.pose_landmarks or []):
            selected = [landmarks[index] for index in MEDIAPIPE_TO_COCO17]
            points = np.array([
                (point.x * width, point.y * height,
                 min(float(point.visibility), float(point.presence)))
                for point in selected
            ], dtype=np.float32)
            visible = points[:, 2] >= self.confidence_threshold
            if not np.any(visible):
                continue
            xy = points[visible, :2]
            bbox = (float(xy[:, 0].min()), float(xy[:, 1].min()),
                    float(xy[:, 0].max()), float(xy[:, 1].max()))
            detections.append(PoseResult(
                points, float(points[visible, 2].mean()), person_id, bbox
            ))
        return detections

    def close(self) -> None:
        for landmarker in self._landmarkers.values():
            landmarker.close()
        self._landmarkers.clear()
        self._timestamps_ms.clear()
