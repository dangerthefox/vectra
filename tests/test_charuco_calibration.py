import json

import cv2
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



def test_charuco_board_renders_and_saves_image(tmp_path) -> None:
    config = CharucoBoardConfig(squares_x=5, squares_y=4)
    image = config.render_image(pixels_per_square=64, margin_pixels=12)
    assert image.shape[1] == 5 * 64 + 2 * 12
    assert image.shape[0] == 4 * 64 + 2 * 12

    destination = config.save_image(tmp_path / "board.png", pixels_per_square=64)
    loaded = cv2.imread(str(destination), cv2.IMREAD_GRAYSCALE)
    assert loaded is not None
    assert loaded.shape == (4 * 64 + 80, 5 * 64 + 80)


def test_board_rejects_unprintably_low_resolution() -> None:
    with pytest.raises(ValueError, match="at least 32"):
        CharucoBoardConfig().render_image(pixels_per_square=16)


def test_intrinsics_json_round_trip(tmp_path) -> None:
    from vectra.calibration.charuco import CameraIntrinsics

    profile = CameraIntrinsics(
        image_width=1280,
        image_height=720,
        camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
        distortion_coefficients=[0.1, -0.02, 0.0, 0.0, 0.0],
        reprojection_error=0.42,
        samples_used=8,
        calibrated_at="2026-12-02T12:00:00+00:00",
    )
    destination = profile.save_json(tmp_path / "front-camera.json")
    restored = CameraIntrinsics.load_json(destination)
    assert restored == profile
    assert json.loads(destination.read_text())["schema_version"] == 1


def test_intrinsics_reject_unknown_profile_version() -> None:
    from vectra.calibration.charuco import CameraIntrinsics

    payload = {
        "schema_version": 99,
        "image_width": 1280,
        "image_height": 720,
        "camera_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "distortion_coefficients": [],
        "reprojection_error": 0.1,
        "samples_used": 5,
        "calibrated_at": "now",
    }
    with pytest.raises(ValueError, match="Unsupported"):
        CameraIntrinsics.from_dict(payload)
