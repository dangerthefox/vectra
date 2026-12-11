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


def test_quality_aware_session_reports_quality_for_usable_frame() -> None:
    session = QualityAwareArucoMarkerCalibrationSession()
    # A detailed checker pattern provides strong edges and contrast.
    yy, xx = np.indices((480, 640))
    frame = (((xx // 24 + yy // 24) % 2) * 255).astype(np.uint8)

    session.detect_frame(frame)

    assert session.last_quality is not None
    assert session.last_quality.width == 640
    assert session.last_quality.height == 480
    assert session.last_quality.status != "reject"
