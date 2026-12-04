"""Tests for multi-view triangulation and robust camera-view rejection."""

import numpy as np

from vectra.fusion.triangulation import CameraObservation, triangulate_skeleton


def test_three_camera_triangulation_rejects_one_gross_outlier():
    intrinsic = np.array([
        [800.0, 0.0, 640.0],
        [0.0, 800.0, 360.0],
        [0.0, 0.0, 1.0],
    ])
    projections = []
    for camera_x in (-0.5, 0.0, 0.5):
        translation = np.array([-camera_x, 0.0, 0.0])
        projections.append(intrinsic @ np.column_stack((np.eye(3), translation)))

    expected = np.array([0.1, 0.2, 3.0])
    homogeneous = np.r_[expected, 1.0]
    observations = []
    for index, projection in enumerate(projections):
        pixel = projection @ homogeneous
        point = pixel[:2] / pixel[2]
        if index == 2:
            point = point + np.array([100.0, 80.0])
        observations.append(CameraObservation(
            camera_id=("left", "front", "right")[index],
            point=(float(point[0]), float(point[1])),
            confidence=0.95,
            projection=projection,
        ))

    diagnostics = {}
    joints, confidence, errors = triangulate_skeleton(
        {"nose": observations}, min_confidence=0.2,
        max_reprojection_error=12.0, diagnostics=diagnostics,
    )

    assert np.allclose(joints["nose"], expected, atol=1e-3)
    assert np.isclose(confidence["nose"], 0.95)
    assert errors["nose"] < 1e-3
    assert diagnostics["nose"]["rejected_views"]["right"] > 12.0


def test_two_camera_triangulation_still_works_without_outlier_rejection():
    intrinsic = np.array([
        [800.0, 0.0, 640.0],
        [0.0, 800.0, 360.0],
        [0.0, 0.0, 1.0],
    ])
    observations = []
    expected = np.array([-0.1, 0.3, 2.5])
    for index, camera_x in enumerate((-0.4, 0.4)):
        projection = intrinsic @ np.column_stack((np.eye(3), [-camera_x, 0.0, 0.0]))
        pixel = projection @ np.r_[expected, 1.0]
        point = pixel[:2] / pixel[2]
        observations.append(CameraObservation(
            camera_id=f"camera-{index}",
            point=(float(point[0]), float(point[1])),
            confidence=0.9,
            projection=projection,
        ))
    joints, _confidence, _errors = triangulate_skeleton({"hip": observations})
    assert np.allclose(joints["hip"], expected, atol=1e-3)
