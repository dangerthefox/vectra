"""Pose inference interfaces."""
from vectra.pose.estimator import PoseEstimator, PoseResult, SyntheticPoseSource

__all__ = ["PoseEstimator", "PoseResult", "SyntheticPoseSource"]

from vectra.pose.multicam import MultiCameraPoseEngine

__all__ += ["MultiCameraPoseEngine"]
