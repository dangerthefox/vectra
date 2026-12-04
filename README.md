# Vectra

**Vectra** is a desktop motion-capture studio for real-time multi-camera 3D full-body pose tracking and VR integration.

The project is being built in deliberate, testable stages. It includes a Qt studio, camera capture, guided per-camera single-ArUco-marker intrinsics, shared-marker multi-camera extrinsics, an OpenPose BODY_25 adapter feeding calibrated multi-camera 3D reconstruction, a 3D viewport, filtering, VRChat OSC, HTTP relay, and motion take recording/playback. Hardware-specific quality still depends on camera placement, calibration, and the user's GPU/model setup.

## Requirements

- Python 3.11 or newer
- Windows, Linux, or macOS desktop environment
- Optional: cameras supported by OpenCV

Python 3.14 is within the declared interpreter range. Some optional machine-learning packages may lag behind the newest Python release; install those separately when needed.

## Install

    git clone https://github.com/dangerthefox/vectra.git
    cd vectra
    python -m venv .venv
    # Windows PowerShell: .venv\\Scripts\\Activate.ps1
    # Linux/macOS: source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -e ".[dev]"

Launch the studio:

    vectra
    # or: python -m vectra

On startup, Vectra displays its branded 10-second splash screen. The first launch then opens Configure Vectra so you can choose recordings, exports, calibration and model folders. These paths are saved in the per-user settings file and can be changed later from Project Explorer → Configure Storage Paths.

## Automatic pose-model downloads

Vectra downloads the selected engine's model assets on first tracking startup and caches them under the configured Vectra model folder (or the provider's documented cache). Existing valid files are reused; Vectra writes downloads atomically and verifies published checksums where available.

- **OpenPose BODY_25:** downloads the official CMU BODY_25 Caffe weights into `<OPENPOSE_MODEL_FOLDER>/pose/body_25/`. This is only the model file: OpenPose's native C++ runtime and Python bindings must still be built separately with `BUILD_PYTHON=ON` for the exact Python interpreter used by Vectra.
- **MediaPipe Pose:** downloads Google's official `pose_landmarker_full.task` asset automatically.
- **Ultralytics YOLO Pose:** downloads the official `yolo11n-pose.pt` weights into Vectra's model folder.
- **YOLO Pose ONNX / DirectML:** downloads the same official YOLO pose weights, exports a fixed 640px ONNX model automatically, and caches both files in Vectra's model folder. Install `python -m pip install -e ".[directml]"` first.

Downloads require an internet connection the first time. If a download is blocked by a proxy/firewall, Vectra reports the source URL and destination path. Custom model paths remain user-managed and are not silently replaced by default models.

## Switchable pose engines

Vectra exposes four selectable pose engines in the Inspector. Select the engine before starting tracking; the selection is saved between launches. All adapters return COCO-17 pixel keypoints so Vectra can keep the same calibrated multi-camera triangulation, skeleton mapping and VR output path.

| Engine | Install / setup | Notes |
|---|---|---|
| **OpenPose BODY_25** | Native OpenPose build with `BUILD_PYTHON=ON`; select its root using **Configure Selected Pose Engine** | Maps BODY_25 into COCO-17. Requires native Python bindings built for the exact Python interpreter and BODY_25 weights. |
| **MediaPipe Pose** | `python -m pip install -e ".[mediapipe]"`; download the official `pose_landmarker_full.task` asset and select it in Vectra | Uses the Tasks Pose Landmarker API and maps its 33 landmarks to COCO-17. |
| **Ultralytics YOLO Pose** | `python -m pip install -e ".[pose]"`; choose a `.pt` pose model using **Configure Selected Pose Engine** | PyTorch inference path, retained as an option. |
| **YOLO Pose (ONNX / DirectML)** | Export a YOLO pose model to ONNX, then run `python -m pip install -e ".[directml]"`; choose the `.onnx` file and DirectML adapter in Vectra | Windows x64 acceleration through ONNX Runtime DirectML. CPU fallback is enabled by default. Adapter index is a DXGI index; verify which physical GPU it maps to in Task Manager. |

For MediaPipe and YOLO, install optional dependencies into the same Python environment used to launch Vectra. For OpenPose, set `OPENPOSE_ROOT`, `OPENPOSE_PYTHON_PATH` and/or `OPENPOSE_MODEL_FOLDER` if the build uses non-default paths.

For the DirectML path, export a fixed-size ONNX pose model from Ultralytics first (run this in the model environment):

    python -c "from ultralytics import YOLO; YOLO('yolo11n-pose.pt').export(format='onnx', imgsz=640, opset=17, simplify=False, dynamic=False)"

Then select **YOLO Pose (ONNX / DirectML)** in the Inspector, choose the resulting `.onnx` file, and select the DirectML adapter index. DirectML adapter numbering is not guaranteed to match Windows' displayed GPU numbering; use Task Manager's GPU Engine graph to confirm which physical GPU is active. The app reports the ONNX Runtime provider and per-camera-set inference time in the tracking monitor. If DirectML cannot initialize and CPU fallback is enabled, ONNX Runtime will retry on CPU.

Official setup references:
- [OpenPose Windows installation](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/installation/0_index.md)
- [OpenPose Python API and BUILD_PYTHON instructions](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/03_python_api.md)
- [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker)
- [Ultralytics pose task](https://docs.ultralytics.com/tasks/pose/)

**OpenPose license notice:** the upstream OpenPose repository describes its license as non-commercial research use. Review the [official license](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE) and obtain appropriate permission before any commercial use or redistribution.

## Current workspace

- Project explorer and workspace navigation
- Camera workspace with local USB/UVC discovery, RTSP/RTSPS/HTTP/HTTPS network streams, saved profiles, recorded-video clip sources, and per-device removal
- Detachable camera preview windows and a live per-camera single-ArUco-marker intrinsic calibration wizard
- single ArUco marker configuration, observation collection, and intrinsic calibration solver
- Printable single ArUco marker image generation
- Versioned JSON persistence for per-camera intrinsic calibration profiles
- Orbitable OpenGL 3D skeleton viewport with floor grid and axes
- Multi-camera shared-marker extrinsics wizard and calibrated projection profile generation
- Calibrated multi-camera reconstruction with switchable OpenPose, MediaPipe, Ultralytics YOLO and YOLO ONNX/DirectML engines, epipolar-assisted cross-camera person association, confidence-weighted DLT triangulation, COCO-to-FBT mapping, and One-Euro filtering
- Persistent pose-engine selector and per-engine model / installation configuration
- VRChat OSC tracker output, optional local HTTP skeleton relay for game clients, SlimeVR VMC OSC input with neutral-pose calibration and tracker-orientation fusion, and JSONL/CSV/BVH take recording/playback
- Responsive dark studio layout with a scrollable Inspector and dockable OSC Debug Logger
- Live COCO-17 skeleton and detection-box overlays on camera preview cards
- Calibration-free multi-camera 2D pose mode: runs the selected detector independently on every connected live camera and draws skeleton/bounding-box overlays on each preview; does not require intrinsics/extrinsics and intentionally does not claim depth, 3D fusion, or metric FBT positions
- Room-wide ArUco marker maps: save unique marker IDs, measured marker size, room-space positions and wall orientations; capture a live reference-camera view to build a metric map from visible markers, then use the room-localization backend to estimate camera pose from overlapping marker IDs
- Live Tracking Monitor with per-camera detection state, detector IDs, epipolar association error, synchronization drops, 3D reconstruction rejection reasons, inference latency, FPS and camera skew
- Adjustable One-Euro min-cutoff / beta controls and per-tracker enable switches with live XYZ readouts
- Dark studio theme and centralized application settings
- Structured logging and initial automated tests

**Room-marker mapping (early implementation):** choose **Room Markers · Auto-Localization Setup** in the Inspector. Select the camera with the widest view of the corner, enter the printed marker side length and anchor ID, then capture a frame containing at least three unique 4x4_50 markers. The anchor defines the room origin; the other marker poses are estimated relative to it. This first pass assumes an approximate 70-degree horizontal field of view and zero lens distortion because it does not yet run a full intrinsic calibration. The map editor allows correcting measured marker poses manually. The backend can localize a camera against at least three mapped markers using robust PnP, but automatic localization is not yet connected to the live 3D tracking worker. Treat this as a room-map creation and localization foundation, not completed calibrated multi-camera 3D tracking.\n\n**Calibration-free camera mode:** choose **Start Uncalibrated Camera Tracking · 2D** in the Inspector to run the selected pose engine on all connected live USB/network cameras without loading any calibration profile. Vectra starts missing previews, feeds each camera's newest frame into a bounded inference mailbox, and draws that camera's COCO-17 skeleton and person box over its own preview. The views are processed independently; this mode does not match identities across cameras, estimate depth, triangulate a 3D skeleton, or send metric VRChat FBT positions. Use **Start Real Tracking** with a completed multi-camera calibration for world-space 3D tracking.\n\nLocal camera discovery uses OpenCV and may take a few seconds while checking device indices. Select **Start Preview** on a discovered device to open a live feed. Use **Add Network Camera** to enter only the camera name and direct stream URL. For HTTPS MJPEG streams, Vectra automatically fetches the server's TLS certificate, calculates its SHA-256 fingerprint, and saves the pin with the profile; no manual fingerprint entry is needed. This is trust-on-first-use, so add cameras only on a network where you trust the camera endpoint. HTTPS fingerprint-pinned previews currently support multipart MJPEG streams; Vectra checks the pinned TLS peer certificate before accepting frames. Saved profiles reload on later launches. Use each device card's **Remove** action to remove a USB camera, saved network camera, or recorded clip from the workspace; saved network-camera removals persist. Use **Manage / Download Pose Models…** in the scrollable Inspector to prepare the selected engine's model assets. The manager supports OpenPose BODY_25, MediaPipe Full, YOLO11n Pose and YOLO11n Pose ONNX / DirectML. Models are installed under Vectra's configured model directory and reused on later launches; framework-specific runtime dependencies remain separate prerequisites. Network feeds retry after failures with an interruptible exponential backoff (1–15 seconds). The ArUco wizard captures views of one printed marker (ID 0, dictionary 4x4_50, 20 cm outer marker side) and saves per-camera intrinsics. Collect at least 10 varied tilted views for every camera at the same resolution/aspect ratio. Then use the Multi-Camera Extrinsics Wizard with both cameras fixed. Show the same physical marker to every camera and capture at least 8 synchronized poses, moving and tilting the marker through the shared tracking area between captures. Frames more than 80 ms apart are rejected. Vectra robustly averages the relative camera transforms, rejects inconsistent samples, and reports pose spread before saving `studio_multicamera.json`. The file `studio_multicamera.template.json` is documentation only and is not a valid calibration. Install the optional YOLO package (`python -m pip install -e ".[pose]"`), select **Start Real Tracking**, and choose the completed multi-camera profile. Vectra then starts the calibrated live camera feeds, runs YOLO pose inference, undistorts keypoints, triangulates 3D joints, maps and filters FBT anchors, and sends optional OSC/HTTP output. There is no synthetic demo tracking button in the main workflow; recorded-take playback remains available for reviewing captured motion. Recorded video clips can be added as camera sources and detached preview windows are available for alignment. OpenCV FFmpeg builds are used with network open/read timeouts when available; actual HTTPS/TLS support depends on the installed OpenCV video backend and the camera server certificate.

The camera sync monitor compares monotonic frame-arrival timestamps and reports inter-feed skew for active previews. This is a timing diagnostic, not genlock or hardware clock synchronization; camera exposure times and network transport latency are not corrected. Profiles are stored in the per-user Vectra configuration directory (`network_cameras.json`). URLs containing usernames or passwords are therefore stored locally in that file; use dedicated low-privilege camera credentials and protect your Windows user account. Encrypted credential storage is a follow-up security improvement.


## SlimeVR orientation input

Vectra can receive SlimeVR Server's VMC OSC output. In Vectra's Inspector, the **IMU Tracker · SlimeVR** panel listens on UDP port **39539** by default. In SlimeVR Server, open **Settings → OSC → VMC**, enable VMC, set **Network Address** to `127.0.0.1`, and set **Port Out** to the same Vectra listen port. SlimeVR's documented VMC Port Out default is 39539; Port In is a different setting and is not used for this connection.

Once tracker packets arrive, Vectra displays the stream status and orientation. Hold a neutral stance and choose **Calibrate Neutral Pose** to capture the current orientations. Enable **Use IMU orientation in skeleton fusion** to use matching SlimeVR tracker rotations for the corresponding Vectra FBT trackers. Camera reconstruction remains authoritative for 3D positions. The fused rotations are sent through Vectra's VRChat OSC output and included in JSONL, CSV, BVH, and HTTP relay frames. **Reset Calibration** clears the saved neutral offsets.

This adapter consumes SlimeVR's VMC OSC output; it does not flash firmware to the ESP32. The ESP32 must already be running compatible SlimeVR firmware and appear as a working tracker in SlimeVR Server. The current fusion maps waist/hip, chest, upper-leg/knee, foot, and upper-arm/elbow tracker roles; it is not a replacement for anatomical inverse kinematics or full-body bone reconstruction.

## Remaining integration work

1. Hardware-timed synchronization, camera exposure controls, and per-camera person-lock UI
2. Anatomical IK, bone-length constraints, floor alignment, and production-grade full-skeleton orientation fusion
3. Resonite protocol adapter (current outbound OSC targets VRChat tracker addresses)
4. Camera-video/keypoint recording, richer timeline editing, and export validation in target applications
5. Production security for remote game relays (the included HTTP relay is local-development only)

## Repository layout

    src/vectra/
      app.py
      config.py
      logging_setup.py
      cameras/
      core/
      ui/
    tests/
    docs/
    assets/
    calibrations/
    models/
    recordings/
    exports/

## Development

    pytest
    ruff check .
    ruff format --check .

See docs/architecture.md for subsystem boundaries and implementation order.

## Branding assets

The Vectra logo is stored at `src/vectra/assets/branding/vectra-logo.webp` and is packaged with the application for the startup splash. The original branding reference is also kept under `assets/branding/`.


## Game relay

Enable **Roblox / HTTP JSON relay** in the inspector to publish the latest tracker positions at `http://127.0.0.1:8765/skeleton`. The relay binds to loopback by default and is intended for local testing; it has no authentication, so do not expose it directly to the public internet. See [the Roblox HttpService example](docs/roblox_http_client.server.luau) for a simple rig-part consumer. For multi-machine access, use a secured network tunnel or authenticated HTTPS reverse proxy.


## Room-mapped multi-camera tracking (early implementation)

Create a fixed room map from at least three visible, uniquely numbered ArUco 4x4_50 markers using **Room Markers · Auto-Localization Setup**. Keep the markers fixed and ensure every tracking camera can see at least three of the mapped markers when it starts. Then choose **Start Room-Mapped 3D Tracking · Multi-Camera** to localize the connected live cameras and triangulate pose joints from two or more views. The first implementation estimates a 70-degree horizontal field of view and zero lens distortion; it removes the need for manually solved camera extrinsics but does not replace accurate intrinsic calibration. Camera localization is cached because the cameras are assumed to remain fixed. Repositioning a camera requires restarting the tracking worker. Three-view triangulation can reject a single grossly inconsistent view when the other views agree.
