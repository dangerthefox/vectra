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

## Current limitations

The first pass uses conservative image-wide thresholds. It does not yet tune
phone exposure/focus controls, compare synchronized cameras, persist camera
quality history, or automatically choose a better camera when one feed drops
below quality. Those are follow-up integration tasks for the camera workspace.
