import pytest

from vectra.calibration.charuco import (
    CharucoBoardConfig,
    CharucoCalibrationSession,
)


def test_charuco_board_rejects_too_few_squares() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        CharucoBoardConfig(squares_x=2)


def test_charuco_board_rejects_invalid_marker_geometry() -> None:
    with pytest.raises(ValueError, match="smaller"):
        CharucoBoardConfig(square_length=0.03, marker_length=0.03)


def test_calibration_requires_five_views() -> None:
    session = CharucoCalibrationSession()
    with pytest.raises(RuntimeError, match="at least 5"):
        session.calibrate()


def test_calibration_session_clear_resets_samples() -> None:
    session = CharucoCalibrationSession()
    assert session.sample_count == 0
    session.clear()
    assert session.sample_count == 0
