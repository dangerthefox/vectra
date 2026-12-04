"""COCO-17 to practical full-body tracker mapping."""
from __future__ import annotations
import numpy as np

COCO_KEYPOINTS = ("nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder",
                  "left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip",
                  "left_knee","right_knee","left_ankle","right_ankle")


def opencv_to_unity(point: list[float] | np.ndarray, scale: float = 1.0,
                    offset: tuple[float,float,float] = (0.0,0.0,0.0),
                    flip_y: bool = True) -> list[float]:
    """Convert a point to Unity axes, optionally flipping OpenCV's downward Y axis.

    Room-map coordinates already use a Y-up frame established by an upright
    anchor marker, so callers using that world frame must set flip_y=False.
    """
    p = np.asarray(point, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)) or scale <= 0:
        raise ValueError("Expected a finite XYZ point and positive scale.")
    converted = np.array([p[0], -p[1] if flip_y else p[1], p[2]])
    return (converted * scale + np.asarray(offset)).tolist()


def map_coco_to_fbt(keypoints: dict[str, list[float]], scale: float = 1.0,
                    offset: tuple[float,float,float] = (0.0,0.0,0.0),
                    flip_y: bool = True) -> dict[str, list[float]]:
    """Map COCO joints into VR-friendly anchors; absent joints are not fabricated."""
    def avg(*names):
        values = [np.asarray(keypoints[n], dtype=float) for n in names if n in keypoints]
        return np.mean(values, axis=0).tolist() if values else None
    mapped = {
        "head": avg("nose", "left_ear", "right_ear"),
        "chest": avg("left_shoulder", "right_shoulder"),
        "hip": avg("left_hip", "right_hip"),
        "left_elbow": avg("left_elbow"), "right_elbow": avg("right_elbow"),
        "left_knee": avg("left_knee"), "right_knee": avg("right_knee"),
        "left_foot": avg("left_ankle"), "right_foot": avg("right_ankle"),
        "left_hand": avg("left_wrist"), "right_hand": avg("right_wrist"),
    }
    return {name: opencv_to_unity(point, scale, offset, flip_y=flip_y)
            for name, point in mapped.items() if point is not None}


def estimate_tracker_rotations(joints: dict[str, list[float]]) -> dict[str, list[float]]:
    """Estimate initial tracker rotations as VRChat XYZ Euler angles in degrees.

    VRChat expects [pitch, yaw, roll] as three floats. These simple estimates
    align pitch and yaw with each tracker bone direction; anatomical IK and
    calibrated pole-vector solving remain separate refinements.
    """
    pairs = {
        "hip": ("hip", "chest"),
        "chest": ("hip", "chest"),
        "head": ("chest", "head"),
        "left_knee": ("hip", "left_knee"),
        "right_knee": ("hip", "right_knee"),
        "left_foot": ("left_knee", "left_foot"),
        "right_foot": ("right_knee", "right_foot"),
        "left_elbow": ("chest", "left_elbow"),
        "right_elbow": ("chest", "right_elbow"),
    }
    rotations = {}
    for tracker, (origin, target) in pairs.items():
        if origin not in joints or target not in joints:
            continue
        direction = np.asarray(joints[target], dtype=float) - np.asarray(joints[origin], dtype=float)
        if not np.all(np.isfinite(direction)) or np.linalg.norm(direction) < 1e-8:
            continue
        x, y, z = direction
        yaw = np.degrees(np.arctan2(x, z))
        pitch = np.degrees(-np.arctan2(y, np.hypot(x, z)))
        rotations[tracker] = [float(pitch), float(yaw), 0.0]
    return rotations


class SkeletonSolver:
    """Convert reconstructed 3D COCO joints into filtered FBT tracker transforms."""
    def __init__(self, scale: float = 1.0, offset=(0.0, 0.0, 0.0)):
        if scale <= 0:
            raise ValueError("Skeleton scale must be positive.")
        self.scale = scale
        self.offset = tuple(float(value) for value in offset)

    def solve(self, joints_3d: dict[str, list[float]]) -> dict:
        positions = map_coco_to_fbt(joints_3d, self.scale, self.offset)
        return {"positions": positions, "rotations": estimate_tracker_rotations(positions)}
