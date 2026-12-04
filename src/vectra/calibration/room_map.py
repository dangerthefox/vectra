"""Room-fixed ArUco marker maps and camera localization.

Marker coordinates are expressed in a shared room frame in metres. A room map
can be authored from measured marker placements; each camera is localized
against the same marker IDs using robust PnP.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class RoomMarker:
    marker_id: int
    size_m: float
    position_m: tuple[float, float, float]
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.marker_id < 0:
            raise ValueError("Marker ID must be non-negative.")
        if not np.isfinite(self.size_m) or self.size_m <= 0:
            raise ValueError("Marker size must be a positive number of metres.")
        if len(self.position_m) != 3 or len(self.rotation_deg) != 3:
            raise ValueError("Marker position and rotation must each contain X, Y and Z.")
        if not np.isfinite(self.position_m).all() or not np.isfinite(self.rotation_deg).all():
            raise ValueError("Marker pose values must be finite.")


@dataclass(frozen=True, slots=True)
class RoomMap:
    name: str
    markers: tuple[RoomMarker, ...]
    dictionary_id: int = cv2.aruco.DICT_4X4_50
    version: int = 1

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError(f"Unsupported room-map version: {self.version}")
        if not self.name.strip():
            raise ValueError("Room map needs a name.")
        if len(self.markers) < 3:
            raise ValueError("Add at least three fixed markers to create a room map.")
        ids = [marker.marker_id for marker in self.markers]
        if len(ids) != len(set(ids)):
            raise ValueError("Every room marker must have a unique ID.")
        dictionary = cv2.aruco.getPredefinedDictionary(self.dictionary_id)
        if any(marker_id >= dictionary.bytesList.shape[0] for marker_id in ids):
            raise ValueError("A marker ID is outside the selected ArUco dictionary.")

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "name": self.name,
            "dictionary_id": self.dictionary_id,
            "markers": [asdict(marker) for marker in self.markers],
            "units": "metres",
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RoomMap":
        if not isinstance(data, dict):
            raise ValueError("Room map must be a JSON object.")
        markers = tuple(
            RoomMarker(
                marker_id=int(item["marker_id"]),
                size_m=float(item["size_m"]),
                position_m=tuple(float(v) for v in item["position_m"]),
                rotation_deg=tuple(float(v) for v in item.get("rotation_deg", (0, 0, 0))),
            )
            for item in data.get("markers", [])
        )
        return cls(
            name=str(data.get("name", "Room")),
            markers=markers,
            dictionary_id=int(data.get("dictionary_id", cv2.aruco.DICT_4X4_50)),
            version=int(data.get("version", 1)),
        )


def save_room_map(room_map: RoomMap, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(room_map.to_dict(), indent=2) + "\n"
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_name = temporary.name
        os.replace(temporary_name, destination)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def load_room_map(path: str | Path) -> RoomMap:
    with Path(path).open("r", encoding="utf-8") as source:
        return RoomMap.from_dict(json.load(source))


def marker_object_corners(size_m: float) -> np.ndarray:
    half = float(size_m) / 2.0
    return np.asarray(
        [[-half, half, 0.0], [half, half, 0.0],
         [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float32,
    )


def _rotation_matrix(rotation_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = np.deg2rad(rotation_deg)
    sx, cx = np.sin(rx), np.cos(rx)
    sy, cy = np.sin(ry), np.cos(ry)
    sz, cz = np.sin(rz), np.cos(rz)
    x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return z @ y @ x

\n
def _euler_xyz_degrees(rotation: np.ndarray) -> tuple[float, float, float]:
    """Convert a rotation matrix composed as Rz @ Ry @ Rx to XYZ Euler angles."""
    sy = float(np.hypot(rotation[0, 0], rotation[1, 0]))
    singular = sy < 1e-8
    if not singular:
        rx = np.arctan2(rotation[2, 1], rotation[2, 2])
        ry = np.arctan2(-rotation[2, 0], sy)
        rz = np.arctan2(rotation[1, 0], rotation[0, 0])
    else:
        rx = np.arctan2(-rotation[1, 2], rotation[1, 1])
        ry = np.arctan2(-rotation[2, 0], sy)
        rz = 0.0
    return tuple(float(value) for value in np.rad2deg([rx, ry, rz]))


def build_room_map_from_reference_view(
    marker_ids: np.ndarray,
    marker_corners: list[np.ndarray],
    marker_size_m: float,
    anchor_marker_id: int,
    camera_matrix: np.ndarray,
    distortion: np.ndarray | None = None,
    *,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    name: str = "Auto-mapped room",
) -> RoomMap:
    """Build a metric room map from one reference-camera view of fixed markers.

    All markers must be visible in the same reference-camera frame. The chosen
    anchor marker defines the room origin and axes. Marker side length provides
    metric scale; the resulting map can then localize another camera from
    overlapping marker IDs.
    """
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("Camera matrix must be 3x3.")
    dist = np.zeros((5, 1), dtype=np.float64) if distortion is None else np.asarray(distortion, dtype=np.float64)
    ids = np.asarray(marker_ids, dtype=np.int32).reshape(-1)
    if len(ids) != len(marker_corners) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Reference view must contain unique marker IDs with matching corners.")
    if len(ids) < 3 or anchor_marker_id not in ids:
        raise ValueError("Show at least 3 different markers, including the chosen anchor marker.")
    if marker_size_m <= 0:
        raise ValueError("Marker side length must be positive.")
    marker_poses = {}
    object_corners = marker_object_corners(marker_size_m).astype(np.float64)
    for marker_id, image_corners in zip(ids, marker_corners):
        image = np.asarray(image_corners, dtype=np.float64).reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(
            object_corners, image, matrix, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok:
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        marker_poses[int(marker_id)] = (rotation, tvec.reshape(3))
    if len(marker_poses) < 3 or anchor_marker_id not in marker_poses:
        raise RuntimeError("Could not estimate at least 3 marker poses in the reference view.")
    anchor_rotation, anchor_translation = marker_poses[anchor_marker_id]
    camera_from_world_rotation = anchor_rotation
    world_from_camera_rotation = camera_from_world_rotation.T
    markers = []
    for marker_id, (camera_rotation, camera_translation) in marker_poses.items():
        world_rotation = world_from_camera_rotation @ camera_rotation
        world_translation = world_from_camera_rotation @ (camera_translation - anchor_translation)
        markers.append(RoomMarker(
            marker_id=marker_id,
            size_m=float(marker_size_m),
            position_m=tuple(float(v) for v in world_translation),
            rotation_deg=_euler_xyz_degrees(world_rotation),
        ))
    # The anchor marker is the world frame by definition; force exact zeros.
    markers = [
        RoomMarker(m.marker_id, m.size_m, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if m.marker_id == anchor_marker_id else m
        for m in markers
    ]
    return RoomMap(name=name, markers=tuple(sorted(markers, key=lambda item: item.marker_id)),
                   dictionary_id=dictionary_id)

def room_object_points(room_map: RoomMap, marker_ids: np.ndarray,
                       marker_corners: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return corresponding room-space and image-space corners for visible markers."""
    object_points, image_points = [], []
    configured = {marker.marker_id: marker for marker in room_map.markers}
    for marker_id, corners in zip(np.asarray(marker_ids).reshape(-1), marker_corners):
        marker = configured.get(int(marker_id))
        if marker is None:
            continue
        local = marker_object_corners(marker.size_m).astype(float)
        world = local @ _rotation_matrix(marker.rotation_deg).T
        world += np.asarray(marker.position_m, dtype=float)
        image = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        object_points.extend(world)
        image_points.extend(image)
    if not object_points:
        return np.empty((0, 3), np.float32), np.empty((0, 2), np.float32)
    return np.asarray(object_points, np.float32), np.asarray(image_points, np.float32)


@dataclass(frozen=True, slots=True)
class CameraLocalization:
    rotation_world_to_camera: np.ndarray
    translation_world_to_camera: np.ndarray
    camera_position_world: np.ndarray
    markers_used: int
    inlier_corners: int
    reprojection_error_px: float


def localize_camera(room_map: RoomMap, marker_ids: np.ndarray,
                    marker_corners: list[np.ndarray], camera_matrix: np.ndarray,
                    distortion: np.ndarray | None = None,
                    *, max_reprojection_error_px: float = 5.0) -> CameraLocalization:
    """Estimate camera pose against known room markers using RANSAC PnP."""
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Camera matrix must be a finite 3x3 intrinsic matrix.")
    dist = np.zeros((5, 1), dtype=np.float64) if distortion is None else np.asarray(distortion, dtype=np.float64)
    object_points, image_points = room_object_points(room_map, marker_ids, marker_corners)
    visible_ids = {
        int(marker_id) for marker_id in np.asarray(marker_ids).reshape(-1)
        if int(marker_id) in {marker.marker_id for marker in room_map.markers}
    }
    if len(visible_ids) < 3 or len(object_points) < 12:
        raise ValueError(
            f"Need at least 3 mapped markers in this camera view; found {len(visible_ids)}."
        )
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        object_points, image_points, matrix, dist,
        iterationsCount=200, reprojectionError=max_reprojection_error_px,
        confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) < 8:
        raise RuntimeError("Could not localize camera: marker geometry is insufficient or inconsistent.")
    selected = inliers.reshape(-1)
    ok, rvec, tvec = cv2.solvePnP(
        object_points[selected], image_points[selected], matrix, dist,
        rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("Camera-pose refinement failed.")
    projected, _ = cv2.projectPoints(object_points[selected], rvec, tvec, matrix, dist)
    errors = np.linalg.norm(projected.reshape(-1, 2) - image_points[selected], axis=1)
    error = float(np.sqrt(np.mean(errors ** 2)))
    if not np.isfinite(error) or error > max_reprojection_error_px:
        raise RuntimeError(
            f"Room-marker reprojection error is {error:.2f}px; "
            f"limit is {max_reprojection_error_px:.2f}px."
        )
    rotation, _ = cv2.Rodrigues(rvec)
    translation = tvec.reshape(3)
    camera_position = -rotation.T @ translation
    return CameraLocalization(
        rotation_world_to_camera=rotation,
        translation_world_to_camera=translation,
        camera_position_world=camera_position,
        markers_used=len(visible_ids),
        inlier_corners=len(selected),
        reprojection_error_px=error,
    )


def detect_room_markers(frame: np.ndarray, room_map: RoomMap):
    """Detect configured marker IDs in a BGR or grayscale camera frame."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot detect room markers in an empty frame.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    dictionary = cv2.aruco.getPredefinedDictionary(room_map.dictionary_id)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, rejected = detector.detectMarkers(gray)
    configured = {marker.marker_id for marker in room_map.markers}
    if ids is None:
        return [], np.empty((0,), dtype=np.int32), rejected
    keep = [i for i, marker_id in enumerate(ids.reshape(-1)) if int(marker_id) in configured]
    return [corners[i] for i in keep], ids.reshape(-1)[keep], rejected
