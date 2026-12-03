"""Tests for synchronized multi-camera extrinsic calibration."""
import numpy as np
from vectra.calibration.extrinsics import BoardPose, projection_matrix, relative_extrinsics


def test_relative_extrinsics_uses_reference_camera_as_world():
    identity=np.eye(3)
    poses={
      "front":BoardPose(identity,np.array([0.0,0.0,0.0])),
      "side":BoardPose(identity,np.array([-1.0,0.0,0.0])),
    }
    result=relative_extrinsics(poses,"front")
    assert np.allclose(result["front"].rotation,identity)
    assert np.allclose(result["front"].translation,[0,0,0])
    assert np.allclose(result["side"].translation,[-1,0,0])


def test_projection_matrix_combines_intrinsics_and_extrinsics():
    k=np.array([[900,0,640],[0,900,360],[0,0,1]],dtype=float)
    pose=BoardPose(np.eye(3),np.array([-1.0,0,0]))
    p=projection_matrix(k,pose)
    assert p.shape==(3,4)
    point=np.array([0.0,0.0,3.0,1.0])
    pixel=p@point
    assert np.allclose(pixel[:2]/pixel[2],[340,360])
