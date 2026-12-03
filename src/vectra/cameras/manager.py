"""OpenCV camera-device discovery and lifecycle management."""

from dataclasses import dataclass

import cv2
from loguru import logger


@dataclass(frozen=True, slots=True)
class CameraDevice:
    """A locally discoverable camera device."""

    index: int
    name: str

    @property
    def identifier(self) -> str:
        return f"opencv:{self.index}"


class CameraManager:
    """Discover local camera devices and own opened capture handles."""

    def __init__(self, probe_limit: int = 8) -> None:
        if probe_limit < 1:
            raise ValueError("probe_limit must be at least 1")
        self.probe_limit = probe_limit
        self._captures: dict[int, cv2.VideoCapture] = {}

    def discover_devices(self) -> list[CameraDevice]:
        """Probe a bounded range of local camera indices."""
        devices: list[CameraDevice] = []
        for index in range(self.probe_limit):
            capture = cv2.VideoCapture(index, cv2.CAP_ANY)
            try:
                if capture.isOpened():
                    ok, _frame = capture.read()
                    if ok:
                        devices.append(CameraDevice(index=index, name=f"Camera {index + 1}"))
                        logger.info("Discovered camera device {}", index)
            finally:
                capture.release()
        return devices

    def open_device(self, index: int) -> cv2.VideoCapture:
        """Open a camera and retain its capture handle."""
        if index in self._captures and self._captures[index].isOpened():
            return self._captures[index]
        capture = cv2.VideoCapture(index, cv2.CAP_ANY)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open camera device {index}")
        self._captures[index] = capture
        logger.info("Opened camera device {}", index)
        return capture

    def close_device(self, index: int) -> None:
        """Release one opened camera, if present."""
        capture = self._captures.pop(index, None)
        if capture is not None:
            capture.release()
            logger.info("Closed camera device {}", index)

    def close_all(self) -> None:
        """Release every camera owned by this manager."""
        for index in tuple(self._captures):
            self.close_device(index)

    def __enter__(self) -> "CameraManager":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close_all()
