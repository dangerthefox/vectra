import pytest

from vectra.calibration.charuco import CameraIntrinsics
from vectra.calibration.profile import CalibrationProfile, CameraCalibration, load_profile, save_profile


def make_intrinsics() -> CameraIntrinsics:
    return CameraIntrinsics(
        image_width=1280,
        image_height=720,
        camera_matrix=[[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
        distortion_coefficients=[0.1, -0.05, 0.0, 0.0, 0.0],
        reprojection_error=0.42,
        samples_used=12,
        calibrated_at="2026-01-01T00:00:00+00:00",
    )


def test_profile_round_trip(tmp_path) -> None:
    profile = CalibrationProfile(
        name="Studio",
        board_config={"squares_x": 7, "squares_y": 5},
        cameras={
            "usb:0": CameraCalibration(
                intrinsics=make_intrinsics(),
                rotation_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                translation_vector=[0.0, 0.0, 0.0],
            )
        },
    )
    path = save_profile(profile, tmp_path / "profiles" / "studio.json")
    assert load_profile(path) == profile


def test_profile_requires_camera() -> None:
    with pytest.raises(ValueError, match="at least one camera"):
        CalibrationProfile(name="Empty", board_config={})


def test_extrinsics_must_be_paired() -> None:
    with pytest.raises(ValueError, match="supplied together"):
        CameraCalibration(intrinsics=make_intrinsics(), rotation_matrix=[[1.0] * 3] * 3)


def test_extrinsics_validate_shapes() -> None:
    with pytest.raises(ValueError, match="3x3"):
        CameraCalibration(
            intrinsics=make_intrinsics(),
            rotation_matrix=[[1.0, 0.0], [0.0, 1.0]],
            translation_vector=[0.0, 0.0, 0.0],
        )



def test_profile_rejects_template_marker() -> None:
    payload = {
        "_template_only": True,
        "version": 1,
        "name": "Template",
        "board_config": {},
        "cameras": {},
    }
    with pytest.raises(ValueError, match="uncalibrated template"):
        CalibrationProfile.from_dict(payload)


def test_profile_rejects_null_intrinsic_template_fields() -> None:
    payload = {
        "version": 1,
        "name": "Incomplete",
        "board_config": {},
        "cameras": {
            "usb:0": {
                "intrinsics": {
                    "schema_version": 1,
                    "image_width": None,
                    "image_height": None,
                    "camera_matrix": None,
                    "distortion_coefficients": None,
                    "reprojection_error": None,
                    "samples_used": None,
                    "calibrated_at": None,
                },
                "rotation_matrix": None,
                "translation_vector": None,
            }
        },
    }
    with pytest.raises(ValueError, match="empty template fields"):
        CalibrationProfile.from_dict(payload)
