"""Quality-gated calibration sessions for difficult phone-camera feeds."""

from __future__ import annotations

import numpy as np

from vectra.calibration.camera_quality import (
    CameraFrameQuality,
    assess_frame_quality,
    prepare_marker_detection_image,
)
from vectra.calibration.charuco import (
    ArucoMarkerCalibrationSession,
    CharucoCalibrationSession,
)


class _QualityAwareDetection:
    """Mixin that enhances only the detector input and rejects unusable frames."""

    last_quality: CameraFrameQuality | None

    def _init_quality_gate(self) -> None:
        self.last_quality = None

    def detect_frame(self, frame: np.ndarray):
        self.last_quality = assess_frame_quality(frame)
        if not self.last_quality.usable_for_calibration:
            return [], None, [], None
        detector_frame = prepare_marker_detection_image(frame)
        return super().detect_frame(detector_frame)


class QualityAwareArucoMarkerCalibrationSession(
    _QualityAwareDetection, ArucoMarkerCalibrationSession
):
    """Single-marker calibration with frame diagnostics and detection enhancement."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_quality_gate()


class QualityAwareCharucoCalibrationSession(
    _QualityAwareDetection, CharucoCalibrationSession
):
    """GridBoard calibration with frame diagnostics and detection enhancement."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_quality_gate()
