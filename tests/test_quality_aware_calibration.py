import numpy as np

from vectra.calibration.quality_session import (
    QualityAwareArucoMarkerCalibrationSession,
)


def test_quality_aware_session_rejects_dark_calibration_frames() -> None:
    session = QualityAwareArucoMarkerCalibrationSession()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert session.add_frame(frame) == 0
    assert session.last_quality is not None
    assert session.last_quality.status == "reject"
    assert not session.last_quality.usable_for_calibration
