"""Single-camera 3D pose approximation.

A single RGB camera cannot recover true depth by triangulation. This engine
uses MediaPipe's metric world landmarks when available; otherwise it produces
a clearly-labelled 2.5D body-relative estimate from COCO-17 image landmarks.
"""
from __future__ import annotations

import numpy as np

from vectra.pose.estimator import PoseEstimator
from vectra.skeleton.solver import COCO_KEYPOINTS, estimate_tracker_rotations, map_coco_to_fbt


class SingleCameraPoseEngine:
    """Process one camera without requiring a multi-camera calibration profile."""

    minimum_cameras = 1
    quality_label = "monocular estimate"

    def __init__(self, estimator=None, assumed_height_m: float = 1.70,
                 min_confidence: float = 0.20) -> None:
        if not 1.0 <= assumed_height_m <= 2.5:
            raise ValueError("Assumed subject height must be between 1.0 and 2.5 metres.")
        self.estimator = estimator or PoseEstimator()
        self.assumed_height_m = float(assumed_height_m)
        self.min_confidence = float(min_confidence)

    def process_frames(self, frames: dict[str, np.ndarray]) -> dict:
        if len(frames) != 1:
            raise ValueError("Single-camera mode requires exactly one fresh camera frame.")
        camera_id, frame = next(iter(frames.items()))
        if frame is None or frame.size == 0 or frame.ndim not in (2, 3):
            raise ValueError("The selected camera supplied an invalid frame.")
        detections = self.estimator.infer(frame)
        if not detections:
            return self._empty_result(camera_id)
        person = max(detections, key=lambda item: item.confidence)
        points = np.asarray(person.keypoints, dtype=np.float64)
        if points.shape[0] != 17 or points.shape[1] < 3:
            raise ValueError("Pose model must return 17 COCO joints with x, y, confidence.")
        valid = np.isfinite(points[:, :3]).all(axis=1) & (points[:, 2] >= self.min_confidence)
        height, width = frame.shape[:2]

        # MediaPipe supplies a learned, body-relative 3D landmark estimate.
        world = getattr(person, "world_keypoints", None)
        if world is not None:
            world = np.asarray(world, dtype=np.float64)
            if world.shape != (17, 3) or not np.isfinite(world).all():
                raise ValueError("MediaPipe world landmarks must be a finite (17, 3) array.")
            # MediaPipe's vertical axis is up; convert to OpenCV's down axis
            # because map_coco_to_fbt performs the established Unity conversion.
            joints_3d = {
                name: [float(world[i, 0]), float(-world[i, 1]), float(world[i, 2])]
                for i, name in enumerate(COCO_KEYPOINTS) if valid[i]
            }
            quality = "MediaPipe world-landmark monocular 3D estimate"
        else:
            # A monocular 2.5D fallback: use apparent body height to estimate
            # scale and preserve articulated 2D offsets. Depth is explicitly
            # not inferred; every joint lies on a camera-parallel plane.
            visible_y = points[valid, 1]
            if visible_y.size < 4:
                return self._empty_result(camera_id)
            top, bottom = float(visible_y.min()), float(visible_y.max())
            pixel_height = max(1.0, bottom - top)
            metres_per_pixel = self.assumed_height_m / pixel_height
            torso_indices = [index for index in (5, 6, 11, 12) if valid[index]]
            hip_indices = [index for index in (11, 12) if valid[index]]
            torso_x = float(np.mean(points[torso_indices, 0])) if torso_indices else float(width * 0.5)
            hip_y = float(np.mean(points[hip_indices, 1])) if hip_indices else float((top + bottom) * 0.5)
            joints_3d = {}
            for i, name in enumerate(COCO_KEYPOINTS):
                if not valid[i]:
                    continue
                x, y = points[i, :2]
                joints_3d[name] = [
                    float((x - torso_x) * metres_per_pixel),
                    float((y - hip_y) * metres_per_pixel),
                    2.0,
                ]
            quality = "2.5D fallback · depth unavailable from one RGB camera"

        fbt = map_coco_to_fbt(joints_3d)
        return {
            "joints_3d": joints_3d,
            "keypoints_2d": {camera_id: points[:, :3].tolist()},
            "frame_sizes": {camera_id: [int(width), int(height)]},
            "fbt": fbt,
            "rotations": estimate_tracker_rotations(fbt),
            "confidence": {name: float(points[i, 2]) for i, name in enumerate(COCO_KEYPOINTS) if name in joints_3d},
            "reprojection_error_px": {},
            "selected_people": {camera_id: int(person.person_id)},
            "camera_diagnostics": {
                camera_id: {
                    "person_id": int(person.person_id),
                    "person_confidence": round(float(person.confidence), 3),
                    "frame_size": [int(width), int(height)],
                }
            },
            "joint_diagnostics": {},
            "rejection_counts": {},
            "tracking_thresholds": {"min_confidence": self.min_confidence},
            "tracking_quality": quality,
        }

    @staticmethod
    def _empty_result(camera_id: str) -> dict:
        return {
            "joints_3d": {}, "keypoints_2d": {}, "frame_sizes": {},
            "fbt": {}, "rotations": {}, "confidence": {},
            "reprojection_error_px": {}, "selected_people": {},
            "camera_diagnostics": {camera_id: {"person_id": None}},
            "joint_diagnostics": {}, "rejection_counts": {},
            "tracking_thresholds": {}, "tracking_quality": "No person detected",
        }
