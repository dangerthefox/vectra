# Additional pose backends

VECTRA normalizes every detector to 17 COCO-ordered keypoints, allowing the selected backend to feed the same multi-camera triangulation and tracker pipeline.

## Available backends

- **YOLO11-Pose**: existing Ultralytics backend; use Nano first on lower-powered hardware.
- **MediaPipe Lite / Full / Heavy**: Google MediaPipe Tasks API; install with `python -m pip install -e ".[pose-mediapipe]"`. The selected model downloads on first use.
- **RTMPose**: MMPoseInferencer `human` alias. Install a mutually compatible OpenMMLab MMPose, MMEngine and MMCV stack using the official MMPose installation guide. Those dependencies are deliberately not pinned in VECTRA because wheel compatibility depends on Python, OS and accelerator. The Model Manager marks RTMPose unavailable when any of those modules is missing; if RTMPose was previously selected, starting tracking switches to YOLO11 with an explanation. VECTRA does not install this stack automatically because MMCV wheels must match the installed PyTorch and platform.
- **OpenPose**: requires an external OpenPose build with `BUILD_PYTHON` enabled and the `pyopenpose` module available on Python's import path. VECTRA expects BODY_25 and maps it to COCO-17. Put the model files under the configured models directory at `openpose`, or change the path passed to `OpenPoseEstimator`.
- **RF-DETR Keypoint**: install with `python -m pip install -e ".[pose-rfdetr]"`. This uses Roboflow's early-access `RFDETRKeypointPreview` COCO-17 model. Its API and checkpoint may change before stable release.

## Geometry is a separate stage

DLT and PnP are not image-based pose detectors. PnP estimates a camera/board pose from known 3D-to-2D correspondences; DLT triangulates detected 2D joints into 3D using calibrated camera projection matrices. VECTRA already uses confidence-weighted DLT with reprojection-error checks in its multi-camera reconstruction stage.

## Multi-person note

OpenPose, RTMPose, RF-DETR and YOLO can return multiple people. The current VECTRA cross-camera engine still selects one person per camera; robust cross-camera identity association is separate work. MediaPipe Pose is configured for one person.

## Hardware guidance

For an older GPU or CPU-only system, begin with MediaPipe Lite or YOLO11 Nano. RTMPose can use CPU inference but its runtime stack is larger. RF-DETR Keypoint's preview model is comparatively heavy on CPU. OpenPose performance depends on its separately built CPU/GPU configuration.

## Known integration limits

The adapters are wired into the common inference protocol, but have not yet been exercised against the user's live cameras or every external runtime version. OpenPose and RTMPose require external installation; RF-DETR is experimental. Validate output, FPS, and keypoint quality on recorded clips before relying on them for live VR tracking.
