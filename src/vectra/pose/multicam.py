"""Calibrated multi-camera pose inference and 3D reconstruction."""
from __future__ import annotations

import time
from typing import Protocol

import cv2
import numpy as np

from vectra.calibration.profile import CalibrationProfile
from vectra.calibration.room_map import RoomMap, detect_room_markers, localize_camera
from vectra.fusion.triangulation import CameraObservation, triangulate_skeleton
from vectra.pose.estimator import PoseEstimator
from vectra.skeleton.solver import (
    COCO_KEYPOINTS,
    estimate_tracker_rotations,
    map_coco_to_fbt,
)


class PoseModel(Protocol):
    def infer(self, frame: np.ndarray): ...


class MultiCameraPoseEngine:
    """Infer COCO keypoints and triangulate them into calibrated world-space anchors.

    Detector IDs are local to each camera. Automatic selection therefore anchors
    on the strongest view and associates detections in other views using epipolar
    geometry instead of independently choosing the most confident person.
    """

    def __init__(
        self,
        profile: CalibrationProfile | None,
        estimator: PoseModel | None = None,
        min_confidence: float = 0.2,
        max_reprojection_error: float = 12.0,
        *,
        room_map: RoomMap | None = None,
        camera_ids: list[str] | tuple[str, ...] | None = None,
        approximate_fov_deg: float = 70.0,
    ):
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("Minimum keypoint confidence must be in [0, 1].")
        if max_reprojection_error <= 0:
            raise ValueError("Maximum reprojection error must be positive.")
        if room_map is None and profile is None:
            raise ValueError("A calibration profile or room marker map is required.")
        if room_map is not None and (not camera_ids or len(set(camera_ids)) < 2):
            raise ValueError("Room-mapped tracking requires at least two unique camera IDs.")
        if not 30.0 <= approximate_fov_deg <= 120.0:
            raise ValueError("Approximate horizontal field of view must be between 30 and 120 degrees.")
        self.profile = profile
        self.room_map = room_map
        self.approximate_fov_deg = float(approximate_fov_deg)
        self._room_localizations = {}
        self._room_localization_report = {}
        self.estimator = estimator or PoseEstimator()
        self.min_confidence = float(min_confidence)
        self.max_reprojection_error = float(max_reprojection_error)
        self.locked_person_ids: dict[str, int] = {}
        self.camera_models: dict[str, tuple[np.ndarray, np.ndarray | None, tuple[int, int]]] = {}
        self.extrinsics: dict[str, np.ndarray] = {}
        self.projections: dict[str, np.ndarray] = {}

        if room_map is not None:
            self.projections = {
                camera_id: np.zeros((3, 4), dtype=np.float64)
                for camera_id in camera_ids
            }
        for camera_id, camera in (profile.cameras.items() if profile is not None else ()):
            if camera.rotation_matrix is None or camera.translation_vector is None:
                continue
            matrix = np.asarray(camera.intrinsics.camera_matrix, dtype=np.float64)
            distortion = np.asarray(
                camera.intrinsics.distortion_coefficients, dtype=np.float64
            )
            if distortion.size == 0:
                distortion = None
            rotation_translation = np.column_stack(
                (
                    np.asarray(camera.rotation_matrix, dtype=np.float64),
                    np.asarray(camera.translation_vector, dtype=np.float64),
                )
            )
            self.camera_models[camera_id] = (
                matrix,
                distortion,
                (camera.intrinsics.image_width, camera.intrinsics.image_height),
            )
            self.extrinsics[camera_id] = rotation_translation
            self.projections[camera_id] = matrix @ rotation_translation

        if len(self.projections) < 2:
            raise ValueError(
                "At least two cameras with saved intrinsics and extrinsics are required."
            )
        if room_map is not None and profile is not None:
            raise ValueError("Choose either a saved calibration profile or room-map localization, not both.")

    def lock_person(self, camera_id: str, person_id: int) -> None:
        """Lock a detector identity for a camera; never silently switch identities."""
        if camera_id not in self.projections:
            raise KeyError(f"Camera {camera_id!r} is not calibrated.")
        self.locked_person_ids[camera_id] = int(person_id)

    def unlock_person(self, camera_id: str) -> None:
        """Return a camera to geometry-assisted automatic person association."""
        self.locked_person_ids.pop(camera_id, None)

    def _camera_projection(
        self, camera_id: str, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        matrix, distortion, calibrated_size = self.camera_models[camera_id]
        height, width = frame.shape[:2]
        calibrated_width, calibrated_height = calibrated_size
        calibrated_aspect = calibrated_width / calibrated_height
        frame_aspect = width / height
        if min(width, height) >= 16 and abs(frame_aspect - calibrated_aspect) > 0.01:
            raise ValueError(
                f"Camera {camera_id} frame aspect ratio {width}x{height} does not "
                f"match calibration {calibrated_width}x{calibrated_height}. "
                "Use the calibrated camera aspect ratio or recalibrate."
            )
        if min(width, height) < 16:
            matrix_for_frame = matrix
        else:
            scale = np.diag(
                [width / calibrated_width, height / calibrated_height, 1.0]
            )
            matrix_for_frame = scale @ matrix
        projection = matrix_for_frame @ self.extrinsics[camera_id]
        return projection, matrix_for_frame, distortion

    @staticmethod
    def _undistort_keypoints(
        keypoints: np.ndarray,
        matrix: np.ndarray,
        distortion: np.ndarray | None,
    ) -> np.ndarray:
        points = np.asarray(keypoints, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] != 17 or points.shape[1] < 3:
            raise ValueError("Pose model must return an array of 17 COCO joints with x, y, confidence.")
        corrected = points[:, :2].copy()
        finite = np.isfinite(corrected).all(axis=1) & np.isfinite(points[:, 2])
        if np.any(finite):
            corrected[finite] = cv2.undistortPoints(
                corrected[finite].reshape(-1, 1, 2),
                matrix,
                distortion,
                P=matrix,
            ).reshape(-1, 2)
        # Non-finite detector output is marked unavailable rather than poisoning
        # the entire frame pair or taking down the worker thread.
        corrected[~finite] = np.nan
        return np.column_stack((corrected, np.clip(np.nan_to_num(points[:, 2]), 0.0, 1.0)))

    @staticmethod
    def _fundamental_matrix(
        projection_a: np.ndarray, projection_b: np.ndarray
    ) -> np.ndarray | None:
        """Compute F from two 3x4 camera projection matrices."""
        try:
            _, _, vt = np.linalg.svd(projection_a)
            center_a = vt[-1]
            epipole_b = projection_b @ center_a
            ex, ey, ez = epipole_b
            skew = np.array([[0.0, -ez, ey], [ez, 0.0, -ex], [-ey, ex, 0.0]])
            fundamental = skew @ projection_b @ np.linalg.pinv(projection_a)
            norm = float(np.linalg.norm(fundamental))
            if not np.isfinite(norm) or norm < 1e-12:
                return None
            return fundamental / norm
        except np.linalg.LinAlgError:
            return None

    def _epipolar_error(self, first: dict, second: dict) -> float:
        fundamental = self._fundamental_matrix(
            first["projection"], second["projection"]
        )
        if fundamental is None:
            return float("inf")
        a = first["keypoints"]
        b = second["keypoints"]
        valid = (
            (a[:, 2] >= self.min_confidence)
            & (b[:, 2] >= self.min_confidence)
            & np.isfinite(a[:, :2]).all(axis=1)
            & np.isfinite(b[:, :2]).all(axis=1)
        )
        if np.count_nonzero(valid) < 3:
            return float("inf")
        points_a = np.column_stack((a[valid, :2], np.ones(np.count_nonzero(valid))))
        points_b = np.column_stack((b[valid, :2], np.ones(np.count_nonzero(valid))))
        lines_b = (fundamental @ points_a.T).T
        lines_a = (fundamental.T @ points_b.T).T
        distance_b = np.abs(np.sum(points_b * lines_b, axis=1)) / np.maximum(
            np.linalg.norm(lines_b[:, :2], axis=1), 1e-9
        )
        distance_a = np.abs(np.sum(points_a * lines_a, axis=1)) / np.maximum(
            np.linalg.norm(lines_a[:, :2], axis=1), 1e-9
        )
        errors = (distance_a + distance_b) * 0.5
        return float(np.median(errors)) if np.all(np.isfinite(errors)) else float("inf")

    def _localize_room_cameras(self, frames: dict[str, np.ndarray]) -> None:
        """Localize fixed cameras once from shared room markers using approximate intrinsics."""
        if self.room_map is None:
            return
        for camera_id, frame in frames.items():
            if camera_id not in self.projections or camera_id in self._room_localizations:
                continue
            if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
                self._room_localization_report[camera_id] = {"status": "invalid_frame"}
                continue
            height, width = frame.shape[:2]
            focal = width / (2.0 * np.tan(np.deg2rad(self.approximate_fov_deg) / 2.0))
            matrix = np.array([
                [focal, 0.0, width / 2.0],
                [0.0, focal, height / 2.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            try:
                corners, ids, _rejected = detect_room_markers(frame, self.room_map)
                if len(ids) < 3:
                    self._room_localization_report[camera_id] = {
                        "status": "waiting_for_markers", "visible_markers": len(ids),
                        "required_markers": 3,
                    }
                    continue
                pose = localize_camera(
                    self.room_map, ids, corners, matrix, np.zeros((5, 1)),
                    max_reprojection_error_px=8.0,
                )
                rotation_translation = np.column_stack((
                    pose.rotation_world_to_camera,
                    pose.translation_world_to_camera,
                ))
                self.camera_models[camera_id] = (
                    matrix, np.zeros((5, 1)), (width, height)
                )
                self.extrinsics[camera_id] = rotation_translation
                self.projections[camera_id] = matrix @ rotation_translation
                self._room_localizations[camera_id] = pose
                self._room_localization_report[camera_id] = {
                    "status": "localized",
                    "markers_used": pose.markers_used,
                    "inlier_corners": pose.inlier_corners,
                    "reprojection_error_px": round(pose.reprojection_error_px, 2),
                    "camera_position_m": [round(float(v), 3) for v in pose.camera_position_world],
                    "intrinsics": "estimated from configured horizontal FOV",
                }
            except (ValueError, RuntimeError, cv2.error) as error:
                self._room_localization_report[camera_id] = {
                    "status": "localization_failed", "error": str(error),
                }

    def process_frames(self, frames: dict[str, np.ndarray]) -> dict:
        """Return reconstructed FBT joints, per-joint confidence and diagnostics."""
        self._localize_room_cameras(frames)
        candidates: dict[str, list[dict]] = {}
        camera_report: dict[str, dict] = {}
        inference_ms = 0.0

        for camera_id, frame in frames.items():
            if camera_id not in self.projections:
                continue
            if self.room_map is not None and camera_id not in self._room_localizations:
                room_status = self._room_localization_report.get(camera_id, {"status": "waiting_for_markers"})
                camera_report[camera_id] = {
                    **room_status, "detection_count": 0,
                    "frame_size": [int(frame.shape[1]), int(frame.shape[0])] if frame is not None and getattr(frame, "ndim", 0) >= 2 else None,
                }
                candidates[camera_id] = []
                continue
            if frame is None or frame.ndim not in (2, 3) or frame.size == 0:
                camera_report[camera_id] = {"status": "invalid_frame", "detection_count": 0}
                continue

            projection, matrix, distortion = self._camera_projection(camera_id, frame)
            started = time.perf_counter()
            infer_for_stream = getattr(self.estimator, "infer_for_stream", None)
            detections = (
                infer_for_stream(frame, camera_id)
                if callable(infer_for_stream)
                else self.estimator.infer(frame)
            )
            inference_ms += (time.perf_counter() - started) * 1000.0
            camera_report[camera_id] = {
                "status": "no_person_detected" if not detections else "detections_available",
                "detection_count": len(detections),
                "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
            }
            if not detections:
                candidates[camera_id] = []
                continue

            camera_candidates = []
            for detection in detections:
                keypoints = self._undistort_keypoints(
                    detection.keypoints, matrix, distortion
                )
                confidence = float(detection.confidence)
                if not np.isfinite(confidence):
                    confidence = float(np.nanmean(keypoints[:, 2]))
                if not np.isfinite(confidence):
                    continue
                confidence = float(np.clip(confidence, 0.0, 1.0))
                raw_keypoints = np.asarray(
                    detection.keypoints, dtype=np.float64
                ).copy()
                invalid_raw = ~np.isfinite(raw_keypoints[:, :3]).all(axis=1)
                raw_keypoints[invalid_raw, :2] = 0.0
                raw_keypoints[invalid_raw, 2] = 0.0
                raw_keypoints[:, 2] = np.clip(
                    np.nan_to_num(raw_keypoints[:, 2]), 0.0, 1.0
                )
                bbox = detection.bbox
                if bbox is not None and not np.isfinite(np.asarray(bbox, dtype=float)).all():
                    bbox = None
                camera_candidates.append({
                    "person_id": int(detection.person_id),
                    "confidence": confidence,
                    "keypoints": keypoints,
                    "raw_keypoints": raw_keypoints,
                    "bbox": bbox,
                    "projection": projection,
                })
            locked_id = self.locked_person_ids.get(camera_id)
            if locked_id is not None:
                camera_candidates = [
                    item for item in camera_candidates if item["person_id"] == locked_id
                ]
                if not camera_candidates:
                    camera_report[camera_id].update({
                        "status": "locked_person_not_detected",
                        "locked_person_id": locked_id,
                    })
            candidates[camera_id] = camera_candidates

        # Prefer an unambiguous or explicitly locked view as the anchor. Evaluate
        # every anchor candidate against the other views so a high-confidence
        # background person cannot win simply by having a larger detector score.
        available = [key for key, values in candidates.items() if values]
        locked_available = [
            key for key in available if key in self.locked_person_ids
        ]
        anchor_id = (
            locked_available[0] if locked_available else
            min(available, key=lambda key: (
                len(candidates[key]),
                -max(item["confidence"] for item in candidates[key]),
            ))
            if available else None
        )
        selected: dict[str, dict] = {}
        association_errors: dict[str, float] = {}
        if anchor_id is not None:
            other_ids = [key for key in available if key != anchor_id]
            hypotheses = []
            for anchor_candidate in candidates[anchor_id]:
                hypothesis = {anchor_id: anchor_candidate}
                errors_for_hypothesis = []
                for camera_id in other_ids:
                    scored = [
                        (
                            self._epipolar_error(anchor_candidate, candidate),
                            candidate,
                        )
                        for candidate in candidates[camera_id]
                    ]
                    scored.sort(key=lambda item: (
                        item[0], -item[1]["confidence"]
                    ))
                    best_error, best_candidate = scored[0]
                    if not np.isfinite(best_error):
                        best_candidate = max(
                            candidates[camera_id],
                            key=lambda item: item["confidence"],
                        )
                    else:
                        errors_for_hypothesis.append(float(best_error))
                    hypothesis[camera_id] = best_candidate
                aggregate_error = (
                    float(np.median(errors_for_hypothesis))
                    if errors_for_hypothesis else float("inf")
                )
                total_confidence = sum(
                    item["confidence"] for item in hypothesis.values()
                )
                hypotheses.append((
                    aggregate_error,
                    -total_confidence,
                    hypothesis,
                ))
            hypotheses.sort(key=lambda item: (item[0], item[1]))
            _score, _confidence_tiebreak, selected = hypotheses[0]
            for camera_id, person in selected.items():
                if camera_id == anchor_id:
                    association_errors[camera_id] = 0.0
                else:
                    error = self._epipolar_error(
                        selected[anchor_id], person
                    )
                    association_errors[camera_id] = (
                        float(error) if np.isfinite(error) else -1.0
                    )

        observations: dict[str, list[CameraObservation]] = {
            name: [] for name in COCO_KEYPOINTS
        }
        people: dict[str, int] = {}
        camera_keypoints: dict[str, list[list[float]]] = {}
        camera_bboxes: dict[str, list[float] | None] = {}
        for camera_id, person in selected.items():
            people[camera_id] = person["person_id"]
            camera_report[camera_id].update({
                "status": "selected",
                "person_id": person["person_id"],
                "person_confidence": round(person["confidence"], 3),
                "association_epipolar_error_px": round(
                    association_errors[camera_id], 2
                ),
            })
            keypoints = person["keypoints"]
            camera_keypoints[camera_id] = person["raw_keypoints"].tolist()
            bbox = person.get("bbox")
            camera_bboxes[camera_id] = (
                [float(value) for value in bbox] if bbox is not None else None
            )
            for index, name in enumerate(COCO_KEYPOINTS):
                x, y, score = keypoints[index]
                if not np.isfinite(x) or not np.isfinite(y) or not np.isfinite(score):
                    continue
                observations[name].append(
                    CameraObservation(
                        camera_id,
                        (float(x), float(y)),
                        float(score),
                        person["projection"],
                    )
                )

        joint_diagnostics: dict[str, dict] = {}
        joints, confidence, residuals = triangulate_skeleton(
            observations,
            self.min_confidence,
            self.max_reprojection_error,
            diagnostics=joint_diagnostics,
        )
        reason_counts: dict[str, int] = {}
        for detail in joint_diagnostics.values():
            reason = detail["reason"]
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        # Room-map world coordinates inherit the upright anchor marker's frame:
        # +Y already points up. Traditional camera calibration uses OpenCV world
        # axes, where +Y points down, and still needs the conversion flip.
        fbt = map_coco_to_fbt(joints, flip_y=self.room_map is None)
        return {
            "joints_3d": joints,
            "fbt": fbt,
            "rotations": estimate_tracker_rotations(fbt),
            "confidence": confidence,
            "reprojection_error_px": residuals,
            "selected_people": people,
            "camera_keypoints": camera_keypoints,
            "camera_bboxes": camera_bboxes,
            "camera_diagnostics": camera_report,
            "room_localization": dict(self._room_localization_report),
            "room_map_mode": self.room_map is not None,
            "joint_diagnostics": joint_diagnostics,
            "rejection_counts": reason_counts,
            "pose_engine": getattr(self.estimator, "name", type(self.estimator).__name__),
            "inference_provider": getattr(self.estimator, "provider", "framework default"),
            "inference_ms": round(inference_ms, 2),
            "tracking_thresholds": {
                "min_confidence": self.min_confidence,
                "max_reprojection_error_px": self.max_reprojection_error,
            },
        }
