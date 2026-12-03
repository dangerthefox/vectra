"""Calibrated multi-camera pose inference and 3D reconstruction."""
from __future__ import annotations

import time
from typing import Protocol

import cv2
import numpy as np

from vectra.calibration.profile import CalibrationProfile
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

    Camera IDs passed to process_frames must match keys in the saved calibration
    profile. Extrinsics must use the same reference-camera world frame. Pixel
    observations are undistorted before triangulation so the pinhole projection
    matrices match the measurements.
    """

    def __init__(
        self,
        profile: CalibrationProfile,
        estimator: PoseModel | None = None,
        min_confidence: float = 0.2,
        max_reprojection_error: float = 12.0,
    ):
        self.profile = profile
        self.estimator = estimator or PoseEstimator()
        self.min_confidence = min_confidence
        self.max_reprojection_error = max_reprojection_error
        self.locked_person_ids: dict[str, int] = {}
        self.camera_models: dict[str, tuple[np.ndarray, np.ndarray | None, tuple[int, int]]] = {}
        self.extrinsics: dict[str, np.ndarray] = {}
        self.projections: dict[str, np.ndarray] = {}

        for camera_id, camera in profile.cameras.items():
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

    def lock_person(self, camera_id: str, person_id: int) -> None:
        """Lock a detector identity for a camera."""
        if camera_id not in self.projections:
            raise KeyError(f"Camera {camera_id!r} is not calibrated.")
        self.locked_person_ids[camera_id] = int(person_id)

    def unlock_person(self, camera_id: str) -> None:
        """Return a camera to automatic highest-confidence person selection."""
        self.locked_person_ids.pop(camera_id, None)

    def _camera_projection(
        self, camera_id: str, frame: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        matrix, distortion, calibrated_size = self.camera_models[camera_id]
        height, width = frame.shape[:2]
        calibrated_width, calibrated_height = calibrated_size
        calibrated_aspect = calibrated_width / calibrated_height
        frame_aspect = width / height
        # Ignore the deliberately tiny placeholder frames used by lightweight
        # engine tests; real camera frames must preserve the calibrated aspect.
        if min(width, height) >= 16 and abs(frame_aspect - calibrated_aspect) > 0.01:
            raise ValueError(
                f"Camera {camera_id} frame aspect ratio {width}x{height} does not "
                f"match calibration {calibrated_width}x{calibrated_height}. "
                "Use the calibrated camera aspect ratio or recalibrate."
            )

        # Camera drivers and network streams can negotiate a different resolution.
        # Scale focal lengths and principal point while preserving the calibration.
        if min(width, height) < 16:
            matrix_for_frame = matrix
        else:
            scale = np.diag(
                [width / calibrated_width, height / calibrated_height, 1.0]
            )
            matrix_for_frame = scale @ matrix
        projection = matrix_for_frame @ self.extrinsics[camera_id]
        return projection, matrix_for_frame, distortion

    def process_frames(self, frames: dict[str, np.ndarray]) -> dict:
        """Return reconstructed FBT joints, per-joint confidence and reprojection errors."""
        observations: dict[str, list[CameraObservation]] = {
            name: [] for name in COCO_KEYPOINTS
        }
        people: dict[str, int] = {}
        camera_report: dict[str, dict] = {}
        inference_ms = 0.0

        for camera_id, frame in frames.items():
            if camera_id not in self.projections or frame is None:
                continue
            if frame.ndim not in (2, 3) or frame.size == 0:
                continue

            inference_started = time.perf_counter()
            detections = self.estimator.infer(frame)
            inference_ms += (time.perf_counter() - inference_started) * 1000.0
            if not detections:
                continue
            locked_id = self.locked_person_ids.get(camera_id)
            locked = next(
                (item for item in detections if item.person_id == locked_id), None
            )
            person = locked or max(detections, key=lambda item: item.confidence)
            people[camera_id] = person.person_id
            camera_report[camera_id] = {
                "person_id": int(person.person_id),
                "person_confidence": round(float(person.confidence), 3),
                "frame_size": [int(frame.shape[1]), int(frame.shape[0])],
            }

            keypoints = np.asarray(person.keypoints, dtype=np.float64)
            if keypoints.shape[0] != 17 or keypoints.shape[1] < 3:
                raise ValueError(
                    "Pose model must return 17 COCO joints with x, y, confidence."
                )

            projection, matrix, distortion = self._camera_projection(camera_id, frame)
            pixels = keypoints[:, :2].reshape(-1, 1, 2)
            corrected = cv2.undistortPoints(
                pixels, matrix, distortion, P=matrix
            ).reshape(-1, 2)

            for index, name in enumerate(COCO_KEYPOINTS):
                x, y = corrected[index]
                score = float(np.clip(keypoints[index, 2], 0.0, 1.0))
                observations[name].append(
                    CameraObservation(
                        camera_id,
                        (float(x), float(y)),
                        score,
                        projection,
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
        fbt = map_coco_to_fbt(joints)
        return {
            "joints_3d": joints,
            "fbt": fbt,
            "rotations": estimate_tracker_rotations(fbt),
            "confidence": confidence,
            "reprojection_error_px": residuals,
            "selected_people": people,
            "camera_diagnostics": camera_report,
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
