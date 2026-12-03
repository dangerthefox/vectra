"""Versioned JSON persistence for Vectra camera calibration profiles."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vectra.calibration.charuco import CameraIntrinsics

PROFILE_VERSION = 1


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    """One camera's intrinsic calibration and optional world extrinsics."""

    intrinsics: CameraIntrinsics
    rotation_matrix: list[list[float]] | None = None
    translation_vector: list[float] | None = None

    def __post_init__(self) -> None:
        if (self.rotation_matrix is None) != (self.translation_vector is None):
            raise ValueError("Rotation and translation must be supplied together.")
        if self.rotation_matrix is not None:
            if len(self.rotation_matrix) != 3 or any(len(row) != 3 for row in self.rotation_matrix):
                raise ValueError("Rotation matrix must be 3x3.")
            if len(self.translation_vector or []) != 3:
                raise ValueError("Translation vector must contain 3 values.")


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    """A named calibration set for one or more camera devices."""

    name: str
    board_config: dict[str, Any]
    cameras: dict[str, CameraCalibration] = field(default_factory=dict)
    version: int = PROFILE_VERSION

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Calibration profile name cannot be empty.")
        if self.version != PROFILE_VERSION:
            raise ValueError(f"Unsupported calibration profile version: {self.version}")
        if not self.cameras:
            raise ValueError("A calibration profile must contain at least one camera.")

    def to_dict(self) -> dict[str, Any]:
        """Convert the profile to JSON-compatible data."""
        return {
            "version": self.version,
            "name": self.name,
            "board_config": self.board_config,
            "cameras": {
                camera_id: {
                    "intrinsics": camera.intrinsics.to_dict(),
                    "rotation_matrix": camera.rotation_matrix,
                    "translation_vector": camera.translation_vector,
                }
                for camera_id, camera in self.cameras.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        """Validate and reconstruct a profile from decoded JSON."""
        if data.get("_template_only"):
            raise ValueError(
                "This file is an uncalibrated template. Complete camera intrinsic "
                "and extrinsic calibration before loading a profile."
            )
        raw_cameras = data.get("cameras")
        if not isinstance(raw_cameras, dict) or not raw_cameras:
            raise ValueError(
                "Calibration profile has no camera calibrations. Calibrate each camera "
                "and solve multi-camera extrinsics before starting live tracking."
            )
        cameras: dict[str, CameraCalibration] = {}
        for camera_id, camera_data in raw_cameras.items():
            if not isinstance(camera_data, dict):
                raise ValueError(f"Calibration entry for {camera_id!r} must be an object.")
            if "intrinsics" not in camera_data:
                raise ValueError(f"Camera {camera_id!r} has no intrinsic calibration.")
            cameras[camera_id] = CameraCalibration(
                intrinsics=CameraIntrinsics.from_dict(camera_data["intrinsics"]),
                rotation_matrix=camera_data.get("rotation_matrix"),
                translation_vector=camera_data.get("translation_vector"),
            )
        return cls(
            name=data["name"],
            board_config=data.get("board_config", {}),
            cameras=cameras,
            version=data.get("version", 0),
        )


def save_profile(profile: CalibrationProfile, path: str | Path) -> Path:
    """Atomically write a calibration profile as readable JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(profile.to_dict(), indent=2, sort_keys=True) + "\n"
    temporary_name: str | None = None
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
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return destination


def load_profile(path: str | Path) -> CalibrationProfile:
    """Load and validate a calibration profile from JSON."""
    with Path(path).open("r", encoding="utf-8") as profile_file:
        data = json.load(profile_file)
    if not isinstance(data, dict):
        raise ValueError("Calibration profile root must be a JSON object.")
    return CalibrationProfile.from_dict(data)
