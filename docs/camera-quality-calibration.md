# Camera quality-aware calibration

VECTRA can assess a frame before using it as a calibration observation. The
quality helpers are backend- and UI-independent, so the same checks can be
used for USB, RTSP/HTTP, and Android phone-camera feeds.

## What is measured

- Frame dimensions (reported as a warning, not an automatic rejection)
- Mean brightness and image contrast
- Laplacian-variance sharpness as a blur indicator
- Approximate high-frequency noise
- Dark and bright clipping fractions

A frame is rejected only when it is severely blurred, nearly black, severely
overexposed, or has almost no contrast. Soft, dim, noisy, and low-resolution
frames remain usable but include diagnostic reasons and a lower quality score.
This is intentional: an inexpensive phone camera should not be disqualified
when it can still see the calibration marker clearly.

## Use the quality-aware session

```python
from vectra.calibration import QualityAwareArucoMarkerCalibrationSession

session = QualityAwareArucoMarkerCalibrationSession()
accepted = session.add_frame(frame)

quality = session.last_quality
if quality is not None:
    print(quality.status, quality.score, quality.reasons)
```

The session enhances a grayscale copy for marker detection when lighting or
contrast is poor. It does not alter the original camera frame or the detected
pixel coordinates used by the calibration solver. Denoising is applied only
when the estimated noise is high, to avoid softening clean marker edges.

The original `ArucoMarkerCalibrationSession` and
`CharucoCalibrationSession` remain available unchanged for existing callers.
Use `QualityAwareCharucoCalibrationSession` for GridBoard calibration.

## Desktop calibration wizard

The per-camera ArUco wizard now uses the quality-aware session. It displays a
live quality score, resolution, brightness, sharpness, estimated noise, and
plain-language reasons. Capture is disabled for frames that fail the minimum
quality gate. Dim and low-contrast frames are enhanced for marker detection;
low-resolution and moderately soft/noisy frames are warnings rather than
automatic failures.

The multi-camera extrinsics wizard reports quality for each camera and blocks
a shared-pose capture if any camera frame fails the quality gate. It also checks
that each camera is running at the same resolution used for its saved intrinsics.
This prevents a resolution mismatch from silently producing invalid camera
geometry.

## Current limitations

The checks are image-wide and do not directly control Android/phone exposure,
focus, gain, or frame rate. Extrinsics capture currently uses the most recent
frame from each camera; it does not yet enforce a hardware-synchronized capture
window. Camera quality history is not persisted between sessions.


## Pose estimation backends

The desktop Pose Model Manager offers YOLO11-Pose and three MediaPipe Pose
Landmarker Tasks models (Lite, Full, and Heavy). MediaPipe 0.10.30 and newer
removed the old `mp.solutions` API, so VECTRA uses the supported
`mediapipe.tasks.vision.PoseLandmarker` API. The selected `.task` model is
downloaded on first use and cached in the user's VECTRA cache directory.
MediaPipe detects one person per camera; choose YOLO-Pose when multi-person
detection is required.

Install the optional backend with:

```powershell
python -m pip install -e ".[pose-mediapipe]"
```
