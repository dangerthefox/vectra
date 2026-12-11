"""Confidence-weighted Direct Linear Transform triangulation with outlier rejection.

A single bad camera view (a mirror, a misread marker, an occluded limb) should not
discard an otherwise well-observed joint. When the full set of views does not fit,
the solver triangulates from every pair of views, counts how many other views agree
with each pair's point, and refits on the largest consensus.

Consensus needs a majority to be meaningful. With exactly three views and one bad
one, two pairs each agree with only two views and geometry cannot say which view is
wrong, so that case is rejected as ambiguous instead of guessed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MIN_CONSENSUS_VIEWS = 3


@dataclass(frozen=True, slots=True)
class CameraObservation:
    """One 2D joint observation and its 3x4 world-to-image projection matrix."""
    camera_id: str
    point: tuple[float, float]
    confidence: float
    projection: np.ndarray

    def __post_init__(self) -> None:
        p = np.asarray(self.projection, dtype=float)
        if p.shape != (3, 4) or not np.all(np.isfinite(p)):
            raise ValueError("Projection matrix must be a finite 3x4 matrix.")
        if not np.all(np.isfinite(self.point)) or not 0 <= self.confidence <= 1:
            raise ValueError("Observation point must be finite and confidence in [0, 1].")


@dataclass(slots=True)
class _Solution:
    xyz: np.ndarray | None
    accepted: list[CameraObservation] = field(default_factory=list)
    dropped: list[CameraObservation] = field(default_factory=list)
    errors: list[float | None] = field(default_factory=list)
    reason: str = "pending"


def _distinct_cameras(observations: list[CameraObservation]) -> int:
    return len({o.camera_id for o in observations})


def _dlt(observations: list[CameraObservation]) -> tuple[np.ndarray | None, str | None]:
    """Weighted DLT. Returns (XYZ, None) on success or (None, reason) on failure."""
    rows = []
    for obs in observations:
        x, y = obs.point
        p = np.asarray(obs.projection, dtype=float)
        weight = np.sqrt(max(obs.confidence, 1e-6))
        rows.extend([weight * (x * p[2] - p[0]), weight * (y * p[2] - p[1])])
    try:
        _, _, vt = np.linalg.svd(np.asarray(rows), full_matrices=False)
    except np.linalg.LinAlgError:
        return None, "svd_failed"
    h = vt[-1]
    if abs(h[3]) < 1e-10:
        return None, "point_at_infinity"
    xyz = h[:3] / h[3]
    if not np.all(np.isfinite(xyz)):
        return None, "non_finite_3d_point"
    return xyz, None


def _pixel_errors(xyz: np.ndarray, observations: list[CameraObservation]) -> list[float | None]:
    """Per-view reprojection error in pixels. None marks a point behind that camera."""
    errors: list[float | None] = []
    for obs in observations:
        projected = np.asarray(obs.projection, dtype=float) @ np.r_[xyz, 1.0]
        if projected[2] <= 1e-9:
            errors.append(None)
        else:
            predicted = projected[:2] / projected[2]
            errors.append(float(np.linalg.norm(predicted - np.asarray(obs.point, dtype=float))))
    return errors


def _rms(errors: list[float]) -> float:
    return math.sqrt(float(np.mean(np.square(errors))))


def _fit_within(views: list[CameraObservation], max_reprojection_error: float) -> tuple[np.ndarray | None, list[float] | None, str]:
    """Fit all views and return (xyz, errors, reason). errors is None if the fit fails."""
    xyz, failure = _dlt(views)
    if xyz is None:
        return None, None, failure or "svd_failed"
    errors = _pixel_errors(xyz, views)
    if any(e is None for e in errors):
        return None, None, "behind_camera"
    if _rms(errors) > max_reprojection_error:
        return None, None, "reprojection_error_too_high"
    return xyz, errors, "accepted"


def _robust_solve(observations: list[CameraObservation], min_confidence: float,
                  max_reprojection_error: float) -> _Solution:
    usable = [o for o in observations if o.confidence >= min_confidence]
    if _distinct_cameras(usable) < 2:
        return _Solution(None, reason="insufficient_confident_views")

    xyz, errors, reason = _fit_within(usable, max_reprojection_error)
    if xyz is not None:
        return _Solution(xyz, accepted=usable, errors=errors, reason="accepted")
    if len(usable) < MIN_CONSENSUS_VIEWS:
        return _Solution(None, accepted=usable, reason=reason)

    # Consensus search: each cross-camera pair proposes a point; count the views it explains.
    best_inliers: list[int] | None = None
    best_key = (0, 0.0)
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            if usable[i].camera_id == usable[j].camera_id:
                continue
            pair_xyz, _ = _dlt([usable[i], usable[j]])
            if pair_xyz is None:
                continue
            pair_errors = _pixel_errors(pair_xyz, usable)
            inliers = [k for k, e in enumerate(pair_errors)
                       if e is not None and e <= max_reprojection_error]
            if _distinct_cameras([usable[k] for k in inliers]) < 2:
                continue
            key = (len(inliers), -sum(pair_errors[k] for k in inliers))
            if key > best_key:
                best_key, best_inliers = key, inliers

    if best_inliers is None or len(best_inliers) < MIN_CONSENSUS_VIEWS:
        return _Solution(None, accepted=usable, reason="ambiguous_outlier_view")

    inlier_views = [usable[k] for k in best_inliers]
    dropped = [usable[k] for k in range(len(usable)) if k not in best_inliers]
    xyz, errors, reason = _fit_within(inlier_views, max_reprojection_error)
    if xyz is None:
        return _Solution(None, accepted=inlier_views, dropped=dropped, reason=reason)
    return _Solution(xyz, accepted=inlier_views, dropped=dropped, errors=errors, reason="accepted")


def triangulate_joint(observations: list[CameraObservation], min_confidence: float = 0.15,
                      max_reprojection_error: float = 12.0) -> tuple[np.ndarray, float, float] | None:
    """Return (XYZ metres, mean confidence, RMS pixel residual), or None if invalid."""
    solution = _robust_solve(observations, min_confidence, max_reprojection_error)
    if solution.xyz is None:
        return None
    rms = _rms([e for e in solution.errors if e is not None])
    confidence = float(np.mean([o.confidence for o in solution.accepted]))
    return solution.xyz, confidence, rms


def triangulate_skeleton(observations: dict[str, list[CameraObservation]], min_confidence: float = 0.15,
                         max_reprojection_error: float = 12.0,
                         diagnostics: dict | None = None) -> tuple[dict[str, list[float]], dict[str, float], dict[str, float]]:
    """Triangulate joints and optionally populate per-joint diagnostics.

    Diagnostics record why each joint was accepted or rejected, plus any views
    dropped as outliers, so a misbehaving camera can be identified in the UI.
    """
    joints: dict[str, list[float]] = {}
    confidence: dict[str, float] = {}
    residuals: dict[str, float] = {}
    for name, views in observations.items():
        solution = _robust_solve(views, min_confidence, max_reprojection_error)
        if diagnostics is not None:
            item = {
                "reason": solution.reason,
                "views": [
                    {"camera": o.camera_id, "xy": [round(float(o.point[0]), 1), round(float(o.point[1]), 1)],
                     "confidence": round(float(o.confidence), 3)}
                    for o in views
                ],
                "usable_views": _distinct_cameras([o for o in views if o.confidence >= min_confidence]),
                "min_confidence": min_confidence,
                "max_reprojection_error_px": max_reprojection_error,
            }
            if solution.dropped:
                item["dropped_outlier_views"] = [o.camera_id for o in solution.dropped]
            if solution.reason == "behind_camera":
                item["behind_cameras"] = [o.camera_id for o in solution.accepted]
            diagnostics[name] = item
        if solution.xyz is None:
            continue
        rms = _rms([e for e in solution.errors if e is not None])
        if diagnostics is not None:
            diagnostics[name]["reprojection_error_px"] = {
                o.camera_id: round(e, 2) for o, e in zip(solution.accepted, solution.errors) if e is not None
            }
            diagnostics[name]["rms_reprojection_error_px"] = round(rms, 2)
        joints[name] = solution.xyz.tolist()
        confidence[name] = float(np.mean([o.confidence for o in solution.accepted]))
        residuals[name] = rms
    return joints, confidence, residuals
