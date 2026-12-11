"""Frame-quality diagnostics and conservative preprocessing for calibration.

The quality metrics are intentionally independent of the UI and camera backend so
USB, network, and phone-camera frames can share the same calibration checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class CameraFrameQuality:
    """Measurable image quality for one camera frame."""

    width: int
    height: int
    brightness: float
    contrast: float
    sharpness: float
    noise_estimate: float
    dark_clipped_fraction: float
    bright_clipped_fraction: float
    score: float
    status: str
    reasons: tuple[str, ...]

    @property
    def usable_for_calibration(self) -> bool:
        """Whether the frame clears the minimum signal-quality safety gate."""
        return self.status != "reject"


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Cannot assess an empty camera frame.")
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 1:
        gray = frame[:, :, 0]
    elif frame.ndim == 3 and frame.shape[2] >= 3:
        gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("Camera frame must be a grayscale or BGR image.")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def assess_frame_quality(
    frame: np.ndarray,
    *,
    minimum_width: int = 320,
    minimum_height: int = 240,
) -> CameraFrameQuality:
    """Measure exposure, contrast, blur, clipping, and approximate sensor noise.

    Low resolution is reported as a warning rather than an automatic rejection:
    small phone cameras can still be useful when the marker is large in-frame.
    """
    gray = _to_gray(frame)
    height, width = gray.shape
    values = gray.astype(np.float32)
    brightness = float(np.mean(values))
    contrast = float(np.std(values))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    smooth = cv2.GaussianBlur(values, (3, 3), 0)
    residual = values - smooth
    residual_median = float(np.median(residual))
    noise_estimate = float(
        np.median(np.abs(residual - residual_median)) / 0.6745
    )
    dark_clipped = float(np.mean(gray <= 5))
    bright_clipped = float(np.mean(gray >= 250))

    reasons: list[str] = []
    reject = False
    if width < minimum_width or height < minimum_height:
        reasons.append(f"Low resolution ({width}x{height}); use a larger marker or closer framing.")
    if sharpness < 8.0:
        reasons.append("Severe blur or motion blur.")
        reject = True
    elif sharpness < 25.0:
        reasons.append("Image is soft; hold the phone still and refocus.")
    if brightness < 8.0:
        reasons.append("Frame is too dark to calibrate reliably.")
        reject = True
    elif brightness < 45.0:
        reasons.append("Low light; add illumination or use exposure enhancement.")
    elif brightness > 248.0:
        reasons.append("Frame is severely overexposed.")
        reject = True
    elif brightness > 220.0:
        reasons.append("Highlights are too bright; reduce exposure if possible.")
    if contrast < 5.0:
        reasons.append("Almost no image contrast.")
        reject = True
    elif contrast < 18.0:
        reasons.append("Low contrast; marker edges may be difficult to detect.")
    if dark_clipped > 0.65:
        reasons.append("Large parts of the image are crushed into black.")
        reject = True
    if bright_clipped > 0.65:
        reasons.append("Large parts of the image are clipped white.")
        reject = True
    if noise_estimate > 18.0:
        reasons.append("High image noise; use more light or a shorter exposure.")
    if not reasons:
        reasons.append("Frame quality is suitable for calibration.")

    score = 1.0
    score -= min(max((25.0 - sharpness) / 25.0, 0.0), 1.0) * 0.30
    score -= min(max((18.0 - contrast) / 18.0, 0.0), 1.0) * 0.20
    score -= min(max((45.0 - brightness) / 45.0, 0.0), 1.0) * 0.15
    score -= min(max((brightness - 220.0) / 35.0, 0.0), 1.0) * 0.15
    score -= min(max((noise_estimate - 8.0) / 24.0, 0.0), 1.0) * 0.10
    score -= min(dark_clipped + bright_clipped, 1.0) * 0.10
    score = float(np.clip(score, 0.0, 1.0))

    status = "reject" if reject else "good" if score >= 0.75 else "fair" if score >= 0.45 else "poor"
    return CameraFrameQuality(
        width=width,
        height=height,
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        noise_estimate=noise_estimate,
        dark_clipped_fraction=dark_clipped,
        bright_clipped_fraction=bright_clipped,
        score=score,
        status=status,
        reasons=tuple(reasons),
    )


def prepare_marker_detection_image(frame: np.ndarray) -> np.ndarray:
    """Prepare a grayscale detection copy without modifying calibration pixels.

    CLAHE is applied to dim or low-contrast frames. Denoising is reserved for
    visibly noisy frames to avoid softening clean marker edges unnecessarily.
    """
    gray = _to_gray(frame)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    residual = gray.astype(np.float32) - cv2.GaussianBlur(
        gray.astype(np.float32), (3, 3), 0
    )
    noise = float(np.median(np.abs(residual - np.median(residual))) / 0.6745)

    prepared = gray
    if contrast < 55.0 or brightness < 85.0 or brightness > 205.0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        prepared = clahe.apply(prepared)
    if noise > 18.0:
        prepared = cv2.fastNlMeansDenoising(
            prepared, None, h=5.0, templateWindowSize=7, searchWindowSize=15
        )
    return prepared
