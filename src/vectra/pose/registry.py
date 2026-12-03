"""Pose-engine registry and lazy factory for switchable Vectra detectors."""
from __future__ import annotations

from pathlib import Path
from typing import Any

POSE_ENGINES = {
    "openpose": "OpenPose BODY_25",
    "mediapipe": "MediaPipe Pose",
    "rtmpose": "RTMPose (MMPose)",
    "yolo": "Ultralytics YOLO Pose",
}


def create_pose_estimator(
    engine_id: str,
    *,
    models_dir: str | Path,
    openpose_root: str | Path | None = None,
    mediapipe_model: str | Path | None = None,
    yolo_model: str | Path | None = None,
) -> Any:
    """Create the selected detector without importing optional frameworks."""
    models = Path(models_dir)
    if engine_id == "openpose":
        from vectra.pose.openpose import OpenPoseEstimator
        return OpenPoseEstimator(root=openpose_root or models / "openpose")
    if engine_id == "mediapipe":
        from vectra.pose.mediapipe import MediaPipePoseEstimator
        return MediaPipePoseEstimator(
            mediapipe_model or models / "pose_landmarker_full.task"
        )
    if engine_id == "rtmpose":
        from vectra.pose.rtmpose import RTMPoseEstimator
        return RTMPoseEstimator()
    if engine_id == "yolo":
        from vectra.pose.estimator import PoseEstimator
        return PoseEstimator(model=str(yolo_model or models / "yolo11n-pose.pt"))
    raise ValueError(
        f"Unknown pose engine {engine_id!r}. Choose one of: {', '.join(POSE_ENGINES)}"
    )
