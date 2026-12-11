"""Robustness tests: outlier view rejection and out-of-order packet handling."""
import numpy as np

from vectra.filters.one_euro import OneEuroFilter
from vectra.fusion.triangulation import CameraObservation, triangulate_joint, triangulate_skeleton


def _cameras():
    p1 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)
    p2 = np.array([[1, 0, 0, -1], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)
    p3 = np.array([[1, 0, 0, 0.5], [0, 1, 0, 0.2], [0, 0, 1, 0]], dtype=float)
    p4 = np.array([[1, 0, 0, -0.3], [0, 1, 0, 0.1], [0, 0, 1, 0]], dtype=float)
    return p1, p2, p3, p4


def _project(p, point):
    q = p @ np.r_[point, 1.0]
    return (q[0] / q[2], q[1] / q[2])


def _views_with_outlier():
    point = np.array([0.2, 0.1, 3.0])
    p1, p2, p3, p4 = _cameras()
    return point, [
        CameraObservation("a", _project(p1, point), 0.95, p1),
        CameraObservation("b", _project(p2, point), 0.95, p2),
        CameraObservation("d", _project(p4, point), 0.90, p4),
        CameraObservation("c", (900.0, -400.0), 0.99, p3),  # confidently wrong detection
    ]


def test_outlier_view_is_dropped_and_joint_still_recovered():
    point, obs = _views_with_outlier()
    result = triangulate_joint(obs, max_reprojection_error=1.0)
    assert result is not None
    xyz, _, rms = result
    assert np.allclose(xyz, point, atol=1e-6)
    assert rms < 1e-6


def test_outlier_rejection_reports_dropped_view_in_diagnostics():
    _, obs = _views_with_outlier()
    diagnostics = {}
    joints, _, _ = triangulate_skeleton({"hip": obs}, max_reprojection_error=1.0, diagnostics=diagnostics)
    assert "hip" in joints
    assert diagnostics["hip"]["reason"] == "accepted"
    assert diagnostics["hip"]["dropped_outlier_views"] == ["c"]


def test_three_views_with_one_outlier_is_rejected_as_ambiguous():
    # With only three views, geometry cannot tell which view is the outlier.
    point, obs = _views_with_outlier()
    diagnostics = {}
    joints, _, _ = triangulate_skeleton({"hip": obs[:2] + obs[3:]}, max_reprojection_error=1.0,
                                        diagnostics=diagnostics)
    assert "hip" not in joints
    assert diagnostics["hip"]["reason"] == "ambiguous_outlier_view"


def test_never_triangulates_from_a_single_camera():
    point = np.array([0.2, 0.1, 3.0])
    p1, p2, _, _ = _cameras()
    obs = [
        CameraObservation("a", _project(p1, point), 0.95, p1),
        CameraObservation("a", _project(p2, point), 0.95, p2),
    ]
    assert triangulate_joint(obs, max_reprojection_error=1.0) is None


def test_duplicate_or_out_of_order_sample_does_not_reset_filter():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    filt([0.0, 0.0, 0.0], 0.00)
    before = filt([1.0, 0.0, 0.0], 0.10)
    stale = filt([50.0, 0.0, 0.0], 0.05)  # arrives late; must be ignored
    assert np.allclose(stale, before)
    duplicate = filt([50.0, 0.0, 0.0], 0.10)
    assert np.allclose(duplicate, before)


def test_derivative_uses_raw_previous_sample():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0, derivative_cutoff=1e6)
    filt([0.0], 0.0)
    filt([1.0], 0.1)  # raw speed 10 units/s
    assert np.isclose(filt._derivative[0], 10.0, atol=1e-3)
