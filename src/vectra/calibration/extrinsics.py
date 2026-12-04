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
    """Estimate board-to-camera pose from one synchronized ChArUco observation."""
    ids = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
    image_points = np.asarray(charuco_corners, dtype=np.float32).reshape(-1, 2)
    object_points = np.asarray(board.getChessboardCorners(), dtype=np.float32)[ids]
    if len(ids) < 6 or len(ids) != len(image_points):
        raise ValueError("At least six matching ChArUco corners are required.")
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


def average_relative_extrinsics(
    samples: list[dict[str, BoardPose]],
    reference_camera: str,
    *,
    minimum_samples: int = 5,
    max_translation_deviation_m: float = 0.20,
    max_rotation_deviation_deg: float = 10.0,
) -> tuple[dict[str, BoardPose], dict[str, dict[str, float]]]:
    """Robustly average repeated synchronized relative-pose estimates.

    Each sample must contain the same camera IDs and describe one shared
    physical marker pose observed by all cameras. Rotation is averaged on
    SO(3) using an SVD projection; translation uses a median after outlier
    rejection. Returns per-camera consistency diagnostics.
    """
    if len(samples) < minimum_samples:
        raise ValueError(
            f"At least {minimum_samples} synchronized marker poses are required; "
            f"received {len(samples)}."
        )
    camera_ids = set(samples[0])
    if reference_camera not in camera_ids or len(camera_ids) < 2:
        raise ValueError("Samples must include the reference and at least one other camera.")
    if any(set(sample) != camera_ids for sample in samples):
        raise ValueError("Every marker pose sample must contain the same cameras.")

    result: dict[str, BoardPose] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    rotation_limit = np.deg2rad(max_rotation_deviation_deg)

    for camera_id in sorted(camera_ids):
        rotations = np.asarray([s[camera_id].rotation for s in samples], dtype=float)
        translations = np.asarray([s[camera_id].translation for s in samples], dtype=float)
        if not np.isfinite(rotations).all() or not np.isfinite(translations).all():
            raise ValueError(f"Non-finite pose estimate for camera {camera_id}.")

        median_t = np.median(translations, axis=0)
        translation_distances = np.linalg.norm(translations - median_t, axis=1)
        translation_mad = float(np.median(np.abs(translation_distances - np.median(translation_distances))))
        translation_limit = min(
            max_translation_deviation_m,
            max(0.03, float(np.median(translation_distances)) + 3.0 * 1.4826 * translation_mad),
        )

        # Use a rotation medoid for outlier detection so one bad planar-PnP
        # solution cannot pull the initial mean away from the valid cluster.
        pairwise_angles = np.empty((len(rotations), len(rotations)), dtype=float)
        for index, candidate in enumerate(rotations):
            relative_candidates = np.einsum("nij,jk->nik", rotations, candidate.T)
            cos_candidates = np.clip(
                (np.trace(relative_candidates, axis1=1, axis2=2) - 1.0) / 2.0,
                -1.0, 1.0,
            )
            pairwise_angles[index] = np.arccos(cos_candidates)
        medoid_index = int(np.argmin(np.median(pairwise_angles, axis=1)))
        rotation_reference = rotations[medoid_index]
        relative = np.einsum("nij,jk->nik", rotations, rotation_reference.T)
        cos_angles = np.clip(
            (np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0
        )
        rotation_angles = np.arccos(cos_angles)
        rotation_median = float(np.median(rotation_angles))
        rotation_mad = float(np.median(np.abs(rotation_angles - rotation_median)))
        angle_limit = min(
            rotation_limit,
            max(np.deg2rad(2.0), rotation_median + 3.0 * 1.4826 * rotation_mad),
        )
        keep = (translation_distances <= translation_limit) & (rotation_angles <= angle_limit)

        if int(keep.sum()) < minimum_samples:
            translation_ok = int((translation_distances <= translation_limit).sum())
            rotation_ok = int((rotation_angles <= angle_limit).sum())
            raise ValueError(
                f"Camera {camera_id} calibration poses are inconsistent: "
                f"only {int(keep.sum())}/{len(samples)} samples agree "
                f"(need {minimum_samples}). "
                f"Translation within limit: {translation_ok}/{len(samples)} "
                f"(limit {translation_limit:.3f} m; observed range "
                f"{float(translation_distances.min()):.3f}–{float(translation_distances.max()):.3f} m). "
                f"Rotation within limit: {rotation_ok}/{len(samples)} "
                f"(limit {np.rad2deg(angle_limit):.1f}°; observed range "
                f"{float(np.rad2deg(rotation_angles).min()):.1f}–"
                f"{float(np.rad2deg(rotation_angles).max()):.1f}°). "
                "Check full marker visibility in both previews, keep phones rigidly fixed, "
                "and capture only when the displayed pair skew is within limit."
            )

        kept_rotations = rotations[keep]
        u, _, vt = np.linalg.svd(kept_rotations.mean(axis=0))
        correction = np.eye(3)
        correction[2, 2] = np.linalg.det(u @ vt)
        averaged_rotation = u @ correction @ vt
        averaged_translation = np.median(translations[keep], axis=0)
        result[camera_id] = BoardPose(averaged_rotation, averaged_translation)

        final_translation_error = np.linalg.norm(translations[keep] - averaged_translation, axis=1)
        final_relative = np.einsum("nij,jk->nik", kept_rotations, averaged_rotation.T)
        final_cos_angles = np.clip(
            (np.trace(final_relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0
        )
        final_rotation_error = np.arccos(final_cos_angles)
        diagnostics[camera_id] = {
            "samples_used": float(keep.sum()),
            "samples_rejected": float(len(samples) - keep.sum()),
            "translation_spread_m": float(np.sqrt(np.mean(final_translation_error ** 2))),
            "rotation_spread_deg": float(np.rad2deg(np.sqrt(np.mean(final_rotation_error ** 2)))),
        }

    result[reference_camera] = BoardPose(np.eye(3), np.zeros(3))
    return result, diagnostics
