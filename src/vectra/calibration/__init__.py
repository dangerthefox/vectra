"""Camera calibration utilities."""

from vectra.calibration.charuco import (
    ArucoMarkerCalibrationSession,
    CharucoCalibrationSession,
    CharucoBoardConfig,
    ArucoMarkerConfig,
    CameraIntrinsics,
)
from vectra.calibration.camera_quality import (
    CameraFrameQuality,
    assess_frame_quality,
    prepare_marker_detection_image,
)
from vectra.calibration.extrinsics import (
    BoardPose,
    calibrate_shared_board,
    projection_matrix,
    relative_extrinsics,
)
from vectra.calibration.quality_session import (
    QualityAwareArucoMarkerCalibrationSession,
    QualityAwareCharucoCalibrationSession,
)

__all__ = [
    "ArucoMarkerCalibrationSession",
    "ArucoMarkerConfig",
    "BoardPose",
    "CameraFrameQuality",
    "CameraIntrinsics",
    "CharucoBoardConfig",
    "CharucoCalibrationSession",
    "QualityAwareArucoMarkerCalibrationSession",
    "QualityAwareCharucoCalibrationSession",
    "assess_frame_quality",
    "calibrate_shared_board",
    "prepare_marker_detection_image",
    "projection_matrix",
    "relative_extrinsics",
]
