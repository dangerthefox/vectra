"""Tests for calibrated multi-camera pose engine."""
import numpy as np

from vectra.calibration.charuco import CameraIntrinsics
from vectra.calibration.profile import CameraCalibration, CalibrationProfile
from vectra.pose.estimator import PoseResult
from vectra.pose.multicam import MultiCameraPoseEngine


def make_profile():
    intrinsics = CameraIntrinsics(
        image_width=640,
        image_height=480,
        camera_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        distortion_coefficients=[],
        reprojection_error=0.1,
        samples_used=5,
        calibrated_at="now",
    )
    return CalibrationProfile(
        name="test",
        board_config={},
        cameras={
            "front": CameraCalibration(
                intrinsics, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]
            ),
            "side": CameraCalibration(
                intrinsics, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [-1, 0, 0]
            ),
        },
    )


class FakeEstimator:
    def infer(self, frame):
        world = np.array([0.2, 0.1, 3.0])
        camera_x = world[0] - (1.0 if frame[0, 0, 0] else 0.0)
        pixel = np.array([camera_x / world[2], world[1] / world[2]])
        points = np.column_stack((np.tile(pixel, (17, 1)), np.full(17, 0.99)))
        return [PoseResult(points, 0.99, person_id=4)]


def test_multicam_engine_reconstructs_world_pose():
    engine = MultiCameraPoseEngine(
        make_profile(), FakeEstimator(), max_reprojection_error=1.0
    )
    result = engine.process_frames({
        "front": np.zeros((1, 1, 1)),
        "side": np.ones((1, 1, 1)),
    })
    assert np.allclose(result["joints_3d"]["nose"], [0.2, 0.1, 3.0], atol=1e-5)
    assert np.allclose(result["fbt"]["hip"], [0.2, -0.1, 3.0], atol=1e-5)
    assert result["selected_people"] == {"front": 4, "side": 4}
    assert len(result["camera_keypoints"]["front"]) == 17


class MultiPersonEstimator:
    def infer(self, frame):
        if frame[0, 0, 0] == 0:
            # Front camera's best visible person anchors the association.
            points = np.tile([0.0667, 0.0333, 0.98], (17, 1))
            return [PoseResult(points, 0.98, person_id=7)]
        # Person 1 has higher detector confidence but is geometrically inconsistent.
        wrong = np.tile([-0.2667, 0.42, 0.99], (17, 1))
        matching = np.tile([-0.2667, 0.0333, 0.65], (17, 1))
        return [
            PoseResult(wrong, 0.99, person_id=1),
            PoseResult(matching, 0.65, person_id=2),
        ]


def test_automatic_person_selection_uses_cross_camera_epipolar_geometry():
    engine = MultiCameraPoseEngine(
        make_profile(), MultiPersonEstimator(), max_reprojection_error=1.0
    )
    result = engine.process_frames({
        "front": np.zeros((1, 1, 1)),
        "side": np.ones((1, 1, 1)),
    })
    assert result["selected_people"] == {"front": 7, "side": 2}
    assert result["camera_diagnostics"]["side"]["association_epipolar_error_px"] < 1.0


def test_locked_person_is_not_silently_replaced_by_another_detection():
    engine = MultiCameraPoseEngine(
        make_profile(), FakeEstimator(), max_reprojection_error=1.0
    )
    engine.lock_person("side", 99)
    result = engine.process_frames({
        "front": np.zeros((1, 1, 1)),
        "side": np.ones((1, 1, 1)),
    })
    assert result["selected_people"] == {"front": 4}
    assert result["camera_diagnostics"]["side"]["status"] == "locked_person_not_detected"
    assert result["camera_diagnostics"]["side"]["locked_person_id"] == 99


class NonFiniteEstimator:
    def infer(self, _frame):
        points = np.tile([10.0, 10.0, 0.95], (17, 1))
        points[0, 0] = np.nan
        return [PoseResult(points, 0.95, person_id=3)]


def test_non_finite_keypoint_is_ignored_without_crashing_frame_pair():
    engine = MultiCameraPoseEngine(
        make_profile(), NonFiniteEstimator(), max_reprojection_error=1.0
    )
    result = engine.process_frames({
        "front": np.zeros((1, 1, 1)),
        "side": np.ones((1, 1, 1)),
    })
    assert "nose" not in result["joints_3d"]
    assert result["joint_diagnostics"]["nose"]["reason"] == "insufficient_confident_views"
    assert result["camera_keypoints"]["front"][0][0] == 0.0
    assert result["camera_keypoints"]["front"][0][2] == 0.0
