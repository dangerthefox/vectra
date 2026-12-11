"""Shared-board multi-camera extrinsic calibration and projection matrices."""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class BoardPose:
    """Pose of the calibration board in one camera coordinate frame."""
    rotation: np.ndarray
    translation: np.ndarray


def solve_board_pose(board, charuco_corners: np.ndarray, charuco_ids: np.ndarray,
                     camera_matrix: np.ndarray, distortion: np.ndarray) -> BoardPose:
    """Estimate board-to-camera pose from one synchronized GridBoard observation.

    `board.getChessboardCorners()` only exists on `cv2.aruco.CharucoBoard`; the
    board built by `CharucoBoardConfig.create_board()` is a `cv2.aruco.GridBoard`,
    which has no such method. `matchImagePoints` is the GridBoard API for pairing
    detected marker corners with their known object-space positions, and is the
    same call `CharucoCalibrationSession.calibrate` already uses for intrinsics.
    """
    object_points, image_points = board.matchImagePoints(charuco_corners, charuco_ids)
    if object_points is None or image_points is None or len(object_points) < 6:
        raise ValueError("At least six matching ArUco marker corners are required.")
    object_points = np.asarray(object_points, dtype=np.float32).reshape(-1, 3)
    image_points = np.asarray(image_points, dtype=np.float32).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(
        object_points, image_points, np.asarray(camera_matrix, dtype=float),
        np.asarray(distortion, dtype=float), flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("OpenCV could not solve the calibration-board pose.")
    rotation, _ = cv2.Rodrigues(rvec)
    return BoardPose(rotation, tvec.reshape(3))


def relative_extrinsics(poses: dict[str, BoardPose], reference_camera: str) -> dict[str, BoardPose]:
    """Express every camera pose relative to the chosen reference camera.

    The reference camera defines world coordinates. Input poses must describe
    the same physical board placement, captured synchronously by all cameras.
    """
    if reference_camera not in poses or len(poses) < 2:
        raise ValueError("At least two camera board poses and a valid reference are required.")
    ref = poses[reference_camera]
    ref_rotation_t = np.asarray(ref.rotation, dtype=float).T
    ref_translation = np.asarray(ref.translation, dtype=float).reshape(3)
    output = {}
    for camera_id, pose in poses.items():
        rotation = np.asarray(pose.rotation, dtype=float) @ ref_rotation_t
        translation = np.asarray(pose.translation, dtype=float).reshape(3) - rotation @ ref_translation
        output[camera_id] = BoardPose(rotation, translation)
    return output


def projection_matrix(camera_matrix: np.ndarray, pose: BoardPose) -> np.ndarray:
    """Build P=K[R|t], mapping reference-world points to image pixels."""
    intrinsic = np.asarray(camera_matrix, dtype=float)
    if intrinsic.shape != (3, 3):
        raise ValueError("Camera intrinsic matrix must be 3x3.")
    return intrinsic @ np.column_stack((pose.rotation, np.asarray(pose.translation).reshape(3)))


def calibrate_shared_board(captures: dict[str, tuple[np.ndarray, np.ndarray]],
                           intrinsics: dict[str, tuple[np.ndarray, np.ndarray]],
                           board, reference_camera: str) -> dict[str, BoardPose]:
    """Solve all camera extrinsics from one synchronized view of a fixed board."""
    if set(captures) != set(intrinsics):
        raise ValueError("Every camera needs both a board observation and intrinsics.")
    poses = {
        camera_id: solve_board_pose(
            board, corners, ids, intrinsics[camera_id][0], intrinsics[camera_id][1]
        )
        for camera_id, (corners, ids) in captures.items()
    }
    return relative_extrinsics(poses, reference_camera)
