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



def test_average_relative_extrinsics_rejects_outlier_and_averages_samples():
    from vectra.calibration.extrinsics import average_relative_extrinsics

    identity = np.eye(3)
    samples = []
    for index in range(8):
        angle = np.deg2rad((index - 3.5) * 0.08)
        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        translation = np.array([-3.05 + index * 0.002, 0.01, 0.0])
        samples.append({
            "reference": BoardPose(identity, np.zeros(3)),
            "side": BoardPose(rotation, translation),
        })

    samples[-1]["side"] = BoardPose(
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([-2.0, 0.8, 0.0]),
    )
    result, diagnostics = average_relative_extrinsics(
        samples, "reference", minimum_samples=5,
    )
    assert np.allclose(result["reference"].rotation, identity)
    assert np.allclose(result["reference"].translation, np.zeros(3))
    assert np.allclose(result["side"].translation, [-3.044, 0.01, 0.0], atol=0.01)
    assert diagnostics["side"]["samples_rejected"] == 1
    assert diagnostics["side"]["samples_used"] == 7
    assert diagnostics["side"]["rotation_spread_deg"] < 0.5


def test_average_relative_extrinsics_requires_consistent_captures():
    import pytest
    from vectra.calibration.extrinsics import average_relative_extrinsics

    samples = []
    for index in range(6):
        samples.append({
            "reference": BoardPose(np.eye(3), np.zeros(3)),
            "side": BoardPose(np.eye(3), np.array([-1.0 + index, 0.0, 0.0])),
        })
    with pytest.raises(ValueError, match="inconsistent"):
        average_relative_extrinsics(samples, "reference", minimum_samples=5)


def test_average_relative_extrinsics_requires_multiple_views():
    import pytest
    from vectra.calibration.extrinsics import average_relative_extrinsics

    sample = {
        "reference": BoardPose(np.eye(3), np.zeros(3)),
        "side": BoardPose(np.eye(3), np.array([-1.0, 0.0, 0.0])),
    }
    with pytest.raises(ValueError, match="At least 5"):
        average_relative_extrinsics([sample] * 4, "reference", minimum_samples=5)
