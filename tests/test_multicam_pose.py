"""Tests for calibrated multi-camera pose engine."""
import numpy as np

from vectra.calibration.charuco import CameraIntrinsics
from vectra.calibration.profile import CameraCalibration, CalibrationProfile
from vectra.pose.estimator import PoseResult
from vectra.pose.multicam import MultiCameraPoseEngine


class FakeEstimator:
    def infer(self, frame):
        world=np.array([0.2,0.1,3.0])
        camera_x=world[0]-(1.0 if frame[0,0,0] else 0.0)
        pixel=np.array([camera_x/world[2],world[1]/world[2]])
        points=np.column_stack((np.tile(pixel,(17,1)),np.full(17,.99)))
        return [PoseResult(points,.99,person_id=4)]


def test_multicam_engine_reconstructs_world_pose():
    intrinsics=CameraIntrinsics(
        image_width=640,image_height=480,
        camera_matrix=[[1,0,0],[0,1,0],[0,0,1]],
        distortion_coefficients=[],reprojection_error=0.1,
        samples_used=5,calibrated_at="now",
    )
    profile=CalibrationProfile(
        name="test",board_config={},
        cameras={
          "front":CameraCalibration(intrinsics,[[1,0,0],[0,1,0],[0,0,1]],[0,0,0]),
          "side":CameraCalibration(intrinsics,[[1,0,0],[0,1,0],[0,0,1]],[-1,0,0]),
        },
    )
    engine=MultiCameraPoseEngine(profile,FakeEstimator(),max_reprojection_error=1.0)
    result=engine.process_frames({
      "front":np.zeros((1,1,1)),
      "side":np.ones((1,1,1)),
    })
    assert np.allclose(result["joints_3d"]["nose"],[.2,.1,3.0],atol=1e-5)
    assert np.allclose(result["fbt"]["hip"],[.2,-.1,3.0],atol=1e-5)
    assert result["selected_people"]=={"front":4,"side":4}
