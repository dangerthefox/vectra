"""ChArUco board detection and monocular camera calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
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
        return asdict(self)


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

    @property
    def sample_count(self) -> int:
        return len(self._all_corners)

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

        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else frame
        )
        detector = cv2.aruco.ArucoDetector(self.dictionary)
        marker_corners, marker_ids, _rejected = detector.detectMarkers(gray)
        if marker_ids is None or len(marker_ids) == 0:
            return 0

        count, corners, ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, self.board
        )
        if corners is None or ids is None or int(count) < self.minimum_corners:
            return int(count or 0)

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
