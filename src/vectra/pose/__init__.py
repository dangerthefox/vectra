"""Pose inference interfaces."""
from vectra.pose.estimator import (
    CallablePoseEstimator,
    MediaPipePoseEstimator,
    OpenPoseEstimator,
    PoseEstimator,
    RFDETRKeypointEstimator,
    RTMPoseEstimator,
    PoseResult,
    SyntheticPoseSource,
    coco17_from_blazepose,
)

__all__ = [
    "CallablePoseEstimator",
    "MediaPipePoseEstimator",
    "OpenPoseEstimator",
    "PoseEstimator",
    "RFDETRKeypointEstimator",
    "RTMPoseEstimator",
    "PoseResult",
    "SyntheticPoseSource",
    "coco17_from_blazepose",
]

from vectra.pose.multicam import MultiCameraPoseEngine

__all__ += ["MultiCameraPoseEngine"]
