"""ArUco GridBoard detection and monocular camera calibration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class CharucoBoardConfig:
    """Physical ArUco GridBoard dimensions, expressed in meters."""

    squares_x: int = 7
    squares_y: int = 5
    square_length: float = 0.04
    marker_length: float = 0.03
    dictionary_id: int = cv2.aruco.DICT_4X4_50

    def __post_init__(self) -> None:
        if self.squares_x < 2 or self.squares_y < 2:
            raise ValueError("An ArUco GridBoard needs at least 2 markers per side.")
        if self.square_length <= 0 or self.marker_length <= 0:
            raise ValueError("Marker dimensions must be positive.")
        if self.marker_length > self.square_length:
            raise ValueError("Marker length cannot exceed the grid cell size.")

    def create_board(self) -> Any:
        dictionary = cv2.aruco.getPredefinedDictionary(self.dictionary_id)
        separation = self.square_length - self.marker_length
        return cv2.aruco.GridBoard(
            (self.squares_x, self.squares_y),
            self.marker_length,
            separation,
            dictionary,
        )

    def render_image(self, pixels_per_square: int = 180, margin_pixels: int = 40) -> np.ndarray:
        if pixels_per_square < 32 or margin_pixels < 0:
            raise ValueError("Invalid board render dimensions.")
        board = self.create_board()
        return board.generateImage(
            (self.squares_x * pixels_per_square + 2 * margin_pixels,
             self.squares_y * pixels_per_square + 2 * margin_pixels),
            marginSize=margin_pixels,
            borderBits=1,
        )

    def save_image(self, path: str | Path, pixels_per_square: int = 180,
                   margin_pixels: int = 40) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), self.render_image(pixels_per_square, margin_pixels)):
            raise OSError(f"Could not write ArUco board image to {destination}")
        return destination


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    """Calibrated pinhole camera model and reprojection error."""
    image_width: int
    image_height: int
    camera_matrix: list[list[float]]
    distortion_coefficients: list[float]
    reprojection_error: float
    samples_used: int
    calibrated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraIntrinsics":
        version = data.get("schema_version", 1)
        if version != 1:
            raise ValueError(f"Unsupported calibration profile version: {version}")
        profile = cls(**{key: value for key, value in data.items() if key != "schema_version"})
        if profile.image_width <= 0 or profile.image_height <= 0:
            raise ValueError("Calibration image dimensions must be positive.")
        if len(profile.camera_matrix) != 3 or any(len(row) != 3 for row in profile.camera_matrix):
            raise ValueError("Camera matrix must be 3x3.")
        if profile.samples_used < 5:
            raise ValueError("A saved calibration must contain at least 5 samples.")
        return profile

    def save_json(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        return destination

    @classmethod
    def load_json(cls, path: str | Path) -> "CameraIntrinsics":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Calibration profile root must be a JSON object.")
        return cls.from_dict(data)


class CharucoCalibrationSession:
    """ArUco GridBoard observation collector (legacy class name retained for imports)."""

    def __init__(self, config: CharucoBoardConfig | None = None, minimum_corners: int = 6) -> None:
        if minimum_corners < 4:
            raise ValueError("minimum_corners must be at least 4.")
        self.config = config or CharucoBoardConfig()
        self.minimum_corners = minimum_corners
        self.board = self.config.create_board()
        self.dictionary = cv2.aruco.getPredefinedDictionary(self.config.dictionary_id)
        params = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(self.dictionary, params)
        self._all_corners: list[np.ndarray] = []
        self._all_ids: list[np.ndarray] = []
        self._image_size: tuple[int, int] | None = None

    @property
    def sample_count(self) -> int:
        return len(self._all_corners)

    def detect_frame(self, frame: np.ndarray):
        if frame is None or frame.size == 0:
            raise ValueError("Cannot detect a board in an empty image.")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _rejected = self._detector.detectMarkers(gray)
        if ids is None or not len(ids):
            return [], None, None, None
        return corners, ids, corners, ids

    def add_frame(self, frame: np.ndarray) -> int:
        if frame is None or frame.size == 0:
            raise ValueError("Cannot calibrate from an empty image.")
        height, width = frame.shape[:2]
        size = (width, height)
        if self._image_size is not None and size != self._image_size:
            raise ValueError(
                f"Frame size changed from {self._image_size} to {size}; "
                "use one fixed camera resolution per calibration."
            )
        corners, ids, _unused_corners, _unused_ids = self.detect_frame(frame)
        count = 0 if ids is None else len(ids)
        if ids is None or count < self.minimum_corners:
            return count
        self._image_size = size
        self._all_corners.append(corners)
        self._all_ids.append(ids)
        return int(count)

    def clear(self) -> None:
        self._all_corners.clear()
        self._all_ids.clear()
        self._image_size = None

    def calibrate(self) -> CameraIntrinsics:
        if len(self._all_corners) < 5:
            raise RuntimeError("Collect at least 5 valid board views before calibration.")
        assert self._image_size is not None
        object_points, image_points = [], []
        for corners, ids in zip(self._all_corners, self._all_ids, strict=True):
            objects, images = self.board.matchImagePoints(corners, ids)
            if objects is not None and images is not None and len(objects) >= 4:
                object_points.append(np.asarray(objects, dtype=np.float32))
                image_points.append(np.asarray(images, dtype=np.float32))
        if len(object_points) < 5:
            raise RuntimeError("Not enough matched ArUco marker corners. Capture more varied views.")
        error, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
            object_points, image_points, self._image_size, None, None
        )
        return CameraIntrinsics(
            image_width=self._image_size[0],
            image_height=self._image_size[1],
            camera_matrix=matrix.astype(float).tolist(),
            distortion_coefficients=distortion.reshape(-1).astype(float).tolist(),
            reprojection_error=float(error),
            samples_used=self.sample_count,
            calibrated_at=datetime.now(timezone.utc).isoformat(),
        )
