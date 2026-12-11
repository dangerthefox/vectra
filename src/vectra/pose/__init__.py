"""Pose inference interfaces."""
from vectra.pose.estimator import (
    CallablePoseEstimator,
    MediaPipePoseEstimator,
    PoseEstimator,
    PoseResult,
    SyntheticPoseSource,
    coco17_from_blazepose,
)

__all__ = [
    "CallablePoseEstimator",
    "MediaPipePoseEstimator",
    "PoseEstimator",
    "PoseResult",
    "SyntheticPoseSource",
    "coco17_from_blazepose",
]

from vectra.pose.multicam import MultiCameraPoseEngine

__all__ += ["MultiCameraPoseEngine"]
