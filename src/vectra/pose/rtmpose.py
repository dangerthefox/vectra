"""MMPose RTMPose inferencer adapter normalized to COCO-17 pixels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vectra.pose.estimator import PoseResult
from vectra.pose.model_assets import ensure_rtmpose_m


class RTMPoseEstimator:
    name = "RTMPose (MMPose)"

    def __init__(
        self,
        model: str = "rtmpose-m_8xb256-420e_coco-256x192",
        models_dir: str | Path = "models",
        confidence_threshold: float = 0.2,
    ) -> None:
        self.model = model
        self.models_dir = Path(models_dir).expanduser()
        self.confidence_threshold = float(confidence_threshold)
        self._inferencer = None

    def load(self) -> None:
        try:
            from mmpose.apis import MMPoseInferencer
        except ImportError as error:
            raise RuntimeError(
                "RTMPose requires a compatible PyTorch, MMCV and MMPose installation. "
                "Follow the official MMPose installation guide; then install the "
                "MMPose package in this Python environment."
            ) from error
        try:
            checkpoint = ensure_rtmpose_m(self.models_dir)
            self._inferencer = MMPoseInferencer(
                pose2d=self.model, pose2d_weights=str(checkpoint)
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not initialize RTMPose model '{self.model}': {error}"
            ) from error

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        if self._inferencer is None:
            self.load()
        if frame is None or frame.size == 0:
            return []
        prediction = next(iter(self._inferencer(frame, return_vis=False)))
        people = prediction.get("predictions", [])
        # MMPoseInferencer returns a batch dimension for a single input image.
        if len(people) == 1 and isinstance(people[0], list):
            people = people[0]
        detections = []
        for person_id, person in enumerate(people):
            keypoints = np.asarray(person.get("keypoints", []), dtype=np.float32)
            scores = np.asarray(person.get("keypoint_scores", []), dtype=np.float32)
            if keypoints.shape != (17, 2):
                continue
            if scores.shape != (17,):
                scores = np.ones(17, dtype=np.float32)
            points = np.column_stack((keypoints, scores)).astype(np.float32)
            visible = scores >= self.confidence_threshold
            if not np.any(visible):
                continue
            xy = keypoints[visible]
            bbox = (float(xy[:, 0].min()), float(xy[:, 1].min()),
                    float(xy[:, 0].max()), float(xy[:, 1].max()))
            detections.append(PoseResult(
                points, float(scores[visible].mean()), person_id, bbox
            ))
        return detections

    def close(self) -> None:
        self._inferencer = None
