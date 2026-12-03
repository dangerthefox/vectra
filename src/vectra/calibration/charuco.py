"""ChArUco board detection and monocular camera calibration."""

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
    """Physical ChArUco board dimensions, expressed in meters."""

    squares_x: int = 7
    squares_y: int = 5
    square_length: float = 0.04
    marker_length: float = 0.02
    dictionary_id: int = cv2.aruco.DICT_4X4_50

    def __post_init__(self) -> None:
        if self.squares_x < 3 or self.squares_y < 3:
            raise ValueError("A ChArUco board needs at least 3 squares per side.")
        if self.square_length <= 0 or self.marker_length <= 0:
            raise ValueError("Board dimensions must be positive.")
        if self.marker_length >= self.square_length:
            raise ValueError("Marker length must be smaller than square length.")

    def create_board(self) -> Any:
        """Build an OpenCV ChArUco board object."""
        dictionary = cv2.aruco.getPredefinedDictionary(self.dictionary_id)
        return cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_length,
            self.marker_length,
            dictionary,
        )

    def render_image(
        self, pixels_per_square: int = 160, margin_pixels: int = 40
    ) -> np.ndarray:
        """Render a high-resolution, print-ready board image.

        Print at 100% scale: the physical square size in this configuration
        must match the measured printed square size used during calibration.
        """
        if pixels_per_square < 32:
            raise ValueError("pixels_per_square must be at least 32.")
        if margin_pixels < 0:
            raise ValueError("margin_pixels cannot be negative.")
        board = self.create_board()
        return board.generateImage(
            (
                self.squares_x * pixels_per_square + 2 * margin_pixels,
                self.squares_y * pixels_per_square + 2 * margin_pixels,
            ),
            marginSize=margin_pixels,
            borderBits=1,
        )

    def save_image(
        self,
        path: str | Path,
        pixels_per_square: int = 160,
        margin_pixels: int = 40,
    ) -> Path:
        """Render and save the board as a PNG or other OpenCV-supported image."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), self.render_image(pixels_per_square, margin_pixels)):
            raise OSError(f"Could not write ChArUco board image to {destination}")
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
        """Return a JSON-serializable calibration profile."""
        return {"schema_version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CameraIntrinsics":
        """Load a profile payload, rejecting unsupported schema versions."""
        version = data.get("schema_version", 1)
        if version != 1:
            raise ValueError(f"Unsupported calibration profile version: {version}")
        payload = {key: value for key, value in data.items() if key != "schema_version"}
        profile = cls(**payload)
        if profile.image_width <= 0 or profile.image_height <= 0:
            raise ValueError("Calibration image dimensions must be positive.")
        if len(profile.camera_matrix) != 3 or any(
            len(row) != 3 for row in profile.camera_matrix
        ):
            raise ValueError("Camera matrix must be 3x3.")
        if profile.samples_used < 5:
            raise ValueError("A saved calibration must contain at least 5 samples.")
        return profile

    def save_json(self, path: str | Path) -> Path:
        """Atomically save this calibration profile as formatted JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(destination)
        return destination

    @classmethod
    def load_json(cls, path: str | Path) -> "CameraIntrinsics":
        """Load and validate a JSON calibration profile."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Calibration profile root must be a JSON object.")
        return cls.from_dict(data)


class CharucoCalibrationSession:
    """Collect ChArUco observations and solve a camera's intrinsic model."""

    def __init__(
        self,
        config: CharucoBoardConfig | None = None,
        minimum_corners: int = 12,
    ) -> None:
        if minimum_corners < 4:
            raise ValueError("minimum_corners must be at least 4.")
        self.config = config or CharucoBoardConfig()
        self.minimum_corners = minimum_corners
        self.board = self.config.create_board()
        self.dictionary = cv2.aruco.getPredefinedDictionary(
            self.config.dictionary_id
        )
        self._all_corners: list[np.ndarray] = []
        self._all_ids: list[np.ndarray] = []
        self._image_size: tuple[int, int] | None = None
        self._charuco_detector = (
            cv2.aruco.CharucoDetector(self.board)
            if hasattr(cv2.aruco, "CharucoDetector")
            else None
        )
        self._marker_detector = cv2.aruco.ArucoDetector(self.dictionary)

    @property
    def sample_count(self) -> int:
        return len(self._all_corners)

    def detect_frame(
        self, frame: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return marker and interpolated ChArUco detections across OpenCV APIs."""
        if frame is None or frame.size == 0:
            raise ValueError("Cannot detect a board in an empty image.")
        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame
        )
        if self._charuco_detector is not None:
            corners, ids, marker_corners, marker_ids = (
                self._charuco_detector.detectBoard(gray)
            )
            if corners is not None and ids is not None:
                corner_total = np.asarray(corners).reshape(-1, 2).shape[0]
                id_total = np.asarray(ids).reshape(-1).shape[0]
                if corner_total != id_total or corner_total == 0:
                    corners, ids = None, None
            return (
                [] if marker_corners is None else marker_corners,
                marker_ids,
                corners,
                ids,
            )

        marker_corners, marker_ids, _rejected = self._marker_detector.detectMarkers(gray)
        if marker_ids is None or len(marker_ids) == 0:
            return marker_corners, marker_ids, None, None
        count, corners, ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, self.board
        )
        if corners is None or ids is None or int(count or 0) == 0:
            return marker_corners, marker_ids, None, None
        return marker_corners, marker_ids, corners, ids

    def add_frame(self, frame: np.ndarray) -> int:
        """Detect and retain a useful ChArUco observation from one frame.

        Returns the number of interpolated ChArUco corners found. Frames with
        too few corners are ignored and do not affect the calibration set.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Cannot calibrate from an empty image.")
        height, width = frame.shape[:2]
        size = (width, height)
        if self._image_size is not None and size != self._image_size:
            raise ValueError(
                f"Frame size changed from {self._image_size} to {size}; "
                "use one fixed camera resolution per calibration."
            )

        _marker_corners, _marker_ids, corners, ids = self.detect_frame(frame)
        count = 0 if corners is None or ids is None else len(ids)
        if corners is None or ids is None or count < self.minimum_corners:
            return count

        self._image_size = size
        self._all_corners.append(corners)
        self._all_ids.append(ids)
        return int(count)

    def clear(self) -> None:
        """Discard collected observations."""
        self._all_corners.clear()
        self._all_ids.clear()
        self._image_size = None

    def calibrate(self) -> CameraIntrinsics:
        """Solve camera intrinsics from the collected board observations."""
        if len(self._all_corners) < 5:
            raise RuntimeError(
                "Collect at least 5 valid board views before calibration."
            )
        assert self._image_size is not None
        if hasattr(self.board, "matchImagePoints"):
            object_points = []
            image_points = []
            for corners, ids in zip(self._all_corners, self._all_ids, strict=True):
                objects, images = self.board.matchImagePoints(corners, ids)
                if objects is not None and images is not None and len(objects) >= 4:
                    object_points.append(np.asarray(objects, dtype=np.float32))
                    image_points.append(np.asarray(images, dtype=np.float32))
            if len(object_points) < 5:
                raise RuntimeError(
                    "Not enough matched ChArUco points to calibrate. Capture more varied board views."
                )
            error, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
                object_points, image_points, self._image_size, None, None
            )
        else:
            error, matrix, distortion, _rvecs, _tvecs = (
                cv2.aruco.calibrateCameraCharuco(
                    self._all_corners,
                    self._all_ids,
                    self.board,
                    self._image_size,
                    None,
                    None,
                )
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
