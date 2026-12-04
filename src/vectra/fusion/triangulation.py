"""Confidence-weighted Direct Linear Transform triangulation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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


def triangulate_joint(observations: list[CameraObservation], min_confidence: float = 0.15,
                      max_reprojection_error: float = 12.0) -> tuple[np.ndarray, float, float] | None:
    """Return (XYZ metres, mean confidence, RMS pixel residual), or None if invalid."""
    usable = [o for o in observations if o.confidence >= min_confidence]
    if len({o.camera_id for o in usable}) < 2:
        return None
    rows = []
    for obs in usable:
        x, y = obs.point
        p = np.asarray(obs.projection, dtype=float)
        weight = np.sqrt(max(obs.confidence, 1e-6))
        rows.extend([weight * (x * p[2] - p[0]), weight * (y * p[2] - p[1])])
    try:
        _, _, vt = np.linalg.svd(np.asarray(rows), full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    h = vt[-1]
    if abs(h[3]) < 1e-10:
        return None
    xyz = h[:3] / h[3]
    if not np.all(np.isfinite(xyz)):
        return None
    residuals = []
    for obs in usable:
        projected = np.asarray(obs.projection) @ np.r_[xyz, 1.0]
        if projected[2] <= 1e-9:
            return None
        predicted = projected[:2] / projected[2]
        residuals.append(float(np.linalg.norm(predicted - obs.point)))
    rms = float(np.sqrt(np.mean(np.square(residuals))))
    if rms > max_reprojection_error:
        return None
    return xyz, float(np.mean([o.confidence for o in usable])), rms


def triangulate_skeleton(observations: dict[str, list[CameraObservation]], min_confidence: float = 0.15,
                         max_reprojection_error: float = 12.0,
                         diagnostics: dict | None = None) -> tuple[dict[str, list[float]], dict[str, float], dict[str, float]]:
    """Triangulate joints and optionally populate per-joint rejection diagnostics."""
    joints, confidence, residuals = {}, {}, {}
    report = diagnostics if diagnostics is not None else None
    for name, views in observations.items():
        usable = [o for o in views if o.confidence >= min_confidence]
        item = {
            "reason": "pending",
            "views": [
                {"camera": o.camera_id, "xy": [round(float(o.point[0]), 1), round(float(o.point[1]), 1)],
                 "confidence": round(float(o.confidence), 3)}
                for o in views
            ],
            "usable_views": len({o.camera_id for o in usable}),
            "min_confidence": min_confidence,
            "max_reprojection_error_px": max_reprojection_error,
        }
        if len({o.camera_id for o in usable}) < 2:
            item["reason"] = "insufficient_confident_views"
            if report is not None:
                report[name] = item
            continue
        def solve_point(selected_views):
            rows = []
            for obs in selected_views:
                x, y = obs.point
                projection = np.asarray(obs.projection, dtype=float)
                weight = np.sqrt(max(obs.confidence, 1e-6))
                rows.extend([
                    weight * (x * projection[2] - projection[0]),
                    weight * (y * projection[2] - projection[1]),
                ])
            try:
                _u, _s, vt = np.linalg.svd(np.asarray(rows), full_matrices=False)
            except np.linalg.LinAlgError:
                return None
            homogeneous = vt[-1]
            if abs(homogeneous[3]) < 1e-10:
                return None
            point = homogeneous[:3] / homogeneous[3]
            return point if np.all(np.isfinite(point)) else None

        xyz = solve_point(usable)
        if xyz is None:
            item["reason"] = "svd_failed_or_point_at_infinity"
            if report is not None:
                report[name] = item
            continue

        def measure(point, selected_views):
            errors = {}
            behind = []
            for obs in selected_views:
                projected = np.asarray(obs.projection) @ np.r_[point, 1.0]
                if projected[2] <= 1e-9:
                    behind.append(obs.camera_id)
                    continue
                predicted = projected[:2] / projected[2]
                errors[obs.camera_id] = float(np.linalg.norm(predicted - obs.point))
            return errors, behind

        point_residuals, behind = measure(xyz, usable)
        if behind:
            item["reason"] = "behind_camera"
            item["behind_cameras"] = behind
            if report is not None:
                report[name] = item
            continue
        inlier_views = list(usable)
        rms = float(np.sqrt(np.mean(np.square(list(point_residuals.values())))))
        # With three or more views, reject one grossly inconsistent observation
        # only when the remaining views independently form a valid 3D solution.
        if len(usable) >= 3 and rms > max_reprojection_error:
            worst_camera = max(point_residuals, key=point_residuals.get)
            candidate_views = [o for o in usable if o.camera_id != worst_camera]
            if len(candidate_views) >= 2:
                candidate_xyz = solve_point(candidate_views)
                if candidate_xyz is not None:
                    candidate_errors, candidate_behind = measure(candidate_xyz, candidate_views)
                    candidate_rms = (
                        float(np.sqrt(np.mean(np.square(list(candidate_errors.values())))))
                        if candidate_errors else float("inf")
                    )
                    if not candidate_behind and candidate_rms <= max_reprojection_error:
                        item["rejected_views"] = {
                            worst_camera: round(point_residuals[worst_camera], 2)
                        }
                        xyz = candidate_xyz
                        inlier_views = candidate_views
                        point_residuals, _ = measure(xyz, usable)
                        rms = candidate_rms
        item["reprojection_error_px"] = {
            camera: round(error, 2) for camera, error in point_residuals.items()
        }
        item["rms_reprojection_error_px"] = round(rms, 2)
        item["inlier_views"] = len(inlier_views)
        if rms > max_reprojection_error:
            item["reason"] = "reprojection_error_too_high"
            if report is not None:
                report[name] = item
            continue
        joints[name] = xyz.tolist()
        confidence[name] = float(np.mean([o.confidence for o in inlier_views]))
        residuals[name] = rms
        item["reason"] = "accepted"
        if report is not None:
            report[name] = item
    return joints, confidence, residuals
