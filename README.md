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

## OpenPose tracking backend

Vectra's live multi-camera tracker now uses **OpenPose BODY_25** through its native Python API. The adapter maps OpenPose's BODY_25 detections into Vectra's current COCO-17 triangulation interface; the additional foot landmarks are retained as a future skeleton/IK extension.

OpenPose is a native C++/Caffe application, not a normal pip dependency. Vectra requires an OpenPose build with **BUILD_PYTHON=ON**, built for the exact Python interpreter and architecture used to launch Vectra. The official Windows portable demo alone is not sufficient because it does not provide the Python binding Vectra needs.

1. Build or install OpenPose for Windows and enable `BUILD_PYTHON=ON` in CMake.
2. Ensure the BODY_25 model exists at `<OpenPose root>\\models\\pose\\body_25\\pose_iter_584000.caffemodel`.
3. In Vectra, click **Configure OpenPose Installation** and select the OpenPose root folder. The expected default Python binding location is `<root>\\build\\python\\openpose\\Release`.
4. If your build uses different locations, set `OPENPOSE_PYTHON_PATH` and/or `OPENPOSE_MODEL_FOLDER` before launching Vectra. `OPENPOSE_ROOT` can also override the selected root.

Official guides:
- [OpenPose Windows installation](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/installation/0_index.md)
- [OpenPose Python API and BUILD_PYTHON instructions](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/03_python_api.md)
- [OpenPose BODY_25 model details](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/doc/01_demo.md)

**License notice:** the upstream OpenPose repository describes its license as non-commercial research use. Review the [official license](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE) and obtain appropriate permission before any commercial use or redistribution.

## Current workspace

- Project explorer and workspace navigation
- Camera workspace with local USB/UVC discovery, RTSP/RTSPS/HTTP/HTTPS network streams, saved profiles, recorded-video clip sources, and per-device removal
- Detachable camera preview windows and a live per-camera single-ArUco-marker intrinsic calibration wizard
- single ArUco marker configuration, observation collection, and intrinsic calibration solver
- Printable single ArUco marker image generation
- Versioned JSON persistence for per-camera intrinsic calibration profiles
- Orbitable OpenGL 3D skeleton viewport with floor grid and axes
- Multi-camera shared-marker extrinsics wizard and calibrated projection profile generation
- Calibrated multi-camera YOLO-Pose reconstruction, confidence-weighted DLT triangulation, COCO-to-FBT mapping, and One-Euro filtering
- Background YOLO11-Pose model manager with Nano/Small/Medium/Large/XLarge downloads, progress reporting, local model selection, and cancellation
- VRChat OSC tracker output, optional local HTTP skeleton relay for game clients, IMU UDP input, and JSONL/CSV/BVH take recording/playback
- Inspector panels for session, calibration, tracking, and OSC
- Dark studio theme and centralized application settings
- Structured logging and initial automated tests

Local camera discovery uses OpenCV and may take a few seconds while checking device indices. Select **Start Preview** on a discovered device to open a live feed. Use **Add Network Camera** to enter only the camera name and direct stream URL. For HTTPS MJPEG streams, Vectra automatically fetches the server's TLS certificate, calculates its SHA-256 fingerprint, and saves the pin with the profile; no manual fingerprint entry is needed. This is trust-on-first-use, so add cameras only on a network where you trust the camera endpoint. HTTPS fingerprint-pinned previews currently support multipart MJPEG streams; Vectra checks the pinned TLS peer certificate before accepting frames. Saved profiles reload on later launches. Use each device card's **Remove** action to remove a USB camera, saved network camera, or recorded clip from the workspace; saved network-camera removals persist. Use **Pose Model Manager · Download YOLO** in the inspector to download and select YOLO11-Pose weights. Models are installed under Vectra's per-user models directory and the selected local weights are used when starting live pose tracking. The manager downloads official Ultralytics release assets; install the optional `.[pose]` package separately before running inference. Network feeds retry after failures with an interruptible exponential backoff (1–15 seconds). The ArUco wizard captures views of one printed marker (ID 0, dictionary 4x4_50, 20 cm outer marker side) and saves per-camera intrinsics. Collect at least 10 varied tilted views for every camera at the same resolution/aspect ratio. Then use the Multi-Camera Extrinsics Wizard with that same physical marker held stationary and visible to at least two cameras simultaneously; save the resulting `studio_multicamera.json`. The file `studio_multicamera.template.json` is documentation only and is not a valid calibration. Install the optional YOLO package (`python -m pip install -e ".[pose]"`), select **Start Real Tracking**, and choose the completed multi-camera profile. Vectra then starts the calibrated live camera feeds, runs YOLO pose inference, undistorts keypoints, triangulates 3D joints, maps and filters FBT anchors, and sends optional OSC/HTTP output. There is no synthetic demo tracking button in the main workflow; recorded-take playback remains available for reviewing captured motion. Recorded video clips can be added as camera sources and detached preview windows are available for alignment. OpenCV FFmpeg builds are used with network open/read timeouts when available; actual HTTPS/TLS support depends on the installed OpenCV video backend and the camera server certificate.

The camera sync monitor compares monotonic frame-arrival timestamps and reports inter-feed skew for active previews. This is a timing diagnostic, not genlock or hardware clock synchronization; camera exposure times and network transport latency are not corrected. Profiles are stored in the per-user Vectra configuration directory (`network_cameras.json`). URLs containing usernames or passwords are therefore stored locally in that file; use dedicated low-privilege camera credentials and protect your Windows user account. Encrypted credential storage is a follow-up security improvement.

## Remaining integration work

1. Hardware-timed synchronization, camera exposure controls, and per-camera person-lock UI
2. Anatomical IK, bone-length constraints, floor alignment, and production-grade orientation/IMU fusion
3. Resonite and SlimeVR protocol adapters (current OSC output targets VRChat tracker addresses)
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
