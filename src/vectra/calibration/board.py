"""Printable ChArUco board image generation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vectra.calibration.charuco import CharucoBoardConfig


def generate_board_image(
    config: CharucoBoardConfig | None = None,
    *,
    width: int = 1600,
    height: int = 1200,
    margin: int = 20,
) -> np.ndarray:
    """Render an 8-bit grayscale ChArUco board image."""
    if width < 100 or height < 100:
        raise ValueError("Board image dimensions must be at least 100 pixels.")
    if margin < 0 or margin * 2 >= min(width, height):
        raise ValueError("Board margin must be non-negative and smaller than half the image.")
    board = (config or CharucoBoardConfig()).create_board()
    return board.generateImage((width, height), marginSize=margin, borderBits=1)


def save_board_image(
    path: str | Path,
    config: CharucoBoardConfig | None = None,
    *,
    width: int = 1600,
    height: int = 1200,
    margin: int = 20,
) -> Path:
    """Generate and save a ChArUco board image."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = generate_board_image(config, width=width, height=height, margin=margin)
    if not cv2.imwrite(str(destination), image):
        raise OSError(f"Could not write ChArUco board image to {destination}")
    return destination
