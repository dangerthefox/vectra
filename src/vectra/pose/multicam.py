"""Calibrated multi-camera YOLO pose inference and 3D reconstruction."""
from __future__ import annotations

from typing import Protocol
import numpy as np

from vectra.calibration.profile import CalibrationProfile
from vectra.fusion.triangulation import CameraObservation, triangulate_skeleton
from vectra.pose.estimator import PoseEstimator
from vectra.skeleton.solver import COCO_KEYPOINTS, estimate_tracker_rotations, map_coco_to_fbt


class PoseModel(Protocol):
    def infer(self, frame: np.ndarray): ...


class MultiCameraPoseEngine:
    """Infer per-view COCO keypoints and triangulate them into world-space FBT anchors.

    Camera IDs passed to process_frames must match keys in the saved calibration
    profile. Extrinsics must share the reference-camera world frame.
    """
    def __init__(self, profile: CalibrationProfile, estimator: PoseModel | None = None,
                 min_confidence: float = 0.2, max_reprojection_error: float = 12.0):
        self.profile=profile
        self.estimator=estimator or PoseEstimator()
        self.min_confidence=min_confidence
        self.max_reprojection_error=max_reprojection_error
        self.locked_person_ids: dict[str, int] = {}
        self.projections={}
        for camera_id,camera in profile.cameras.items():
            if camera.rotation_matrix is None or camera.translation_vector is None:
                continue
            k=np.asarray(camera.intrinsics.camera_matrix,dtype=float)
            extrinsic=np.column_stack((np.asarray(camera.rotation_matrix,dtype=float),
                                       np.asarray(camera.translation_vector,dtype=float)))
            self.projections[camera_id]=k@extrinsic
        if len(self.projections)<2:
            raise ValueError("At least two cameras with saved intrinsics and extrinsics are required.")

    def lock_person(self, camera_id: str, person_id: int) -> None:
        """Lock one detector identity for a camera to prevent background-person swaps."""
        if camera_id not in self.projections:
            raise KeyError(f"Camera {camera_id!r} is not calibrated.")
        self.locked_person_ids[camera_id] = int(person_id)

    def unlock_person(self, camera_id: str) -> None:
        """Return a camera to automatic highest-confidence person selection."""
        self.locked_person_ids.pop(camera_id, None)

    def process_frames(self, frames: dict[str,np.ndarray]) -> dict:
        """Return reconstructed FBT joints, per-joint confidence and reprojection errors."""
        observations: dict[str,list[CameraObservation]]={name:[] for name in COCO_KEYPOINTS}
        people={}
        for camera_id,frame in frames.items():
            if camera_id not in self.projections or frame is None:
                continue
            detections=self.estimator.infer(frame)
            if not detections:
                continue
            locked_id = self.locked_person_ids.get(camera_id)
            locked = next((item for item in detections if item.person_id == locked_id), None)
            person = locked or max(detections,key=lambda item:item.confidence)
            people[camera_id]=person.person_id
            keypoints=np.asarray(person.keypoints,dtype=float)
            if keypoints.shape[0]!=17 or keypoints.shape[1]<3:
                raise ValueError("Pose model must return 17 COCO joints with x, y, confidence.")
            for index,name in enumerate(COCO_KEYPOINTS):
                x,y,score=keypoints[index,:3]
                observations[name].append(CameraObservation(
                    camera_id,(float(x),float(y)),float(np.clip(score,0,1)),
                    self.projections[camera_id],
                ))
        joints,confidence,residuals=triangulate_skeleton(
            observations,self.min_confidence,self.max_reprojection_error
        )
        return {
            "joints_3d":joints,
            "fbt":map_coco_to_fbt(joints),
            "rotations":estimate_tracker_rotations(map_coco_to_fbt(joints)),
            "confidence":confidence,
            "reprojection_error_px":residuals,
            "selected_people":people,
        }
