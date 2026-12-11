import numpy as np
import pytest

from vectra.calibration.camera_quality import (
    assess_frame_quality,
    prepare_marker_detection_image,
)


def test_empty_frame_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        assess_frame_quality(np.empty((0, 0), dtype=np.uint8))


def test_clean_high_contrast_frame_is_usable() -> None:
    frame = np.zeros((480, 640), dtype=np.uint8)
    frame[:, 320:] = 255
    quality = assess_frame_quality(frame)
    assert quality.usable_for_calibration
    assert quality.width == 640
    assert quality.height == 480
    assert 0.0 <= quality.score <= 1.0


def test_completely_dark_frame_is_rejected() -> None:
    quality = assess_frame_quality(np.zeros((480, 640), dtype=np.uint8))
    assert not quality.usable_for_calibration
    assert quality.status == "reject"


def test_low_resolution_is_warning_not_automatic_rejection() -> None:
    frame = np.tile(np.array([0, 255], dtype=np.uint8), (120, 160))
    quality = assess_frame_quality(frame)
    assert quality.usable_for_calibration
    assert any("Low resolution" in reason for reason in quality.reasons)


def test_marker_preprocessing_returns_grayscale_copy() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, 80:] = 100
    prepared = prepare_marker_detection_image(frame)
    assert prepared.shape == frame.shape[:2]
    assert prepared.dtype == np.uint8
    assert frame.shape[2] == 3
