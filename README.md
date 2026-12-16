# Vectra

**Vectra** is a desktop motion-capture studio for real-time multi-camera 3D full-body pose tracking and VR integration.

The project is being built in deliberate, testable stages. It now includes a working Qt studio, camera capture, guided per-camera single-ArUco-marker intrinsics, shared-marker multi-camera extrinsics, selectable single-camera monocular and calibrated multi-camera pose engines, a 3D viewport, filtering, VRChat OSC, SlimeVR VMC output, HTTP relay, and motion take recording/playback. Hardware-specific quality still depends on camera placement, calibration, and the user's GPU/model setup.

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

Install optional YOLO pose inference for live multi-camera tracking:

    python -m pip install -e ".[pose]"
    # Reinstall the contrib build last so cv2.aruco remains available:
    python -m pip install --force-reinstall --no-deps opencv-contrib-python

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
- Selectable single-camera monocular mode with MediaPipe world-landmark support when available and an explicitly labelled 2.5D fallback when true depth is unavailable
- SlimeVR VMC output over UDP/OSC (default loopback destination 127.0.0.1:39540), independently selectable alongside VRChat OSC
- Background YOLO11-Pose model manager with Nano/Small/Medium/Large/XLarge downloads, progress reporting, local model selection, and cancellation
- VRChat OSC tracker output, optional local HTTP skeleton relay for game clients, IMU UDP input, and JSONL/CSV/BVH take recording/playback
- Inspector panels for session, calibration, tracking, VRChat OSC, and SlimeVR VMC
- Dark studio theme and centralized application settings
- Structured logging and initial automated tests

Local camera discovery uses OpenCV and may take a few seconds while checking device indices. Select **Start Preview** on a discovered device to open a live feed. Use **Add Network Camera** to enter only the camera name and direct stream URL. For HTTPS MJPEG streams, Vectra automatically fetches the server's TLS certificate, calculates its SHA-256 fingerprint, and saves the pin with the profile; no manual fingerprint entry is needed. This is trust-on-first-use, so add cameras only on a network where you trust the camera endpoint. HTTPS fingerprint-pinned previews currently support multipart MJPEG streams; Vectra checks the pinned TLS peer certificate before accepting frames. Saved profiles reload on later launches. Use each device card's **Remove** action to remove a USB camera, saved network camera, or recorded clip from the workspace; saved network-camera removals persist. Use **Pose Model Manager · Download YOLO** in the inspector to download and select YOLO11-Pose weights. Models are installed under Vectra's per-user models directory and the selected local weights are used when starting live pose tracking. The manager downloads official Ultralytics release assets; install the optional `.[pose]` package separately before running inference. Network feeds retry after failures with an interruptible exponential backoff (1–15 seconds). The ArUco wizard captures views of one printed marker (ID 0, dictionary 4x4_50, 20 cm outer marker side) and saves per-camera intrinsics. Collect at least 10 varied tilted views for every camera at the same resolution/aspect ratio. Then use the Multi-Camera Extrinsics Wizard with that same physical marker held stationary and visible to at least two cameras simultaneously; save the resulting `studio_multicamera.json`. The file `studio_multicamera.template.json` is documentation only and is not a valid calibration. Select **Multi-camera · calibrated 3D** or **Single-camera · monocular** in the inspector before starting tracking. Multi-camera mode requires at least two cameras and a completed `studio_multicamera.json` profile. Single-camera mode asks you to choose one live source and does not require multi-camera calibration. A single ordinary RGB camera cannot triangulate depth: Vectra uses MediaPipe world landmarks if the selected backend supplies them, otherwise it clearly labels its result as a 2.5D approximation rather than true measured 3D. Install the optional YOLO package (`python -m pip install -e ".[pose]"`) before running YOLO inference. In multi-camera mode, Vectra starts the calibrated live feeds, runs pose inference, undistorts keypoints, triangulates 3D joints, maps and filters FBT anchors, and sends optional OSC/HTTP output. In single-camera mode, it processes only the selected camera and reports whether the result is a model-provided world-landmark estimate or the lower-confidence 2.5D fallback. There is no synthetic demo tracking button in the main workflow; recorded-take playback remains available for reviewing captured motion. To send motion to SlimeVR on the same PC, open SlimeVR Server → Settings → VMC, enable VMC input, and leave **Port In** at `39540` (or enter your configured port in Vectra). In Vectra, enable **SlimeVR VMC output**; the default destination is `127.0.0.1:39540`. Keep **VRChat OSC** enabled too only if you also want Vectra's direct VRChat tracker output. VMC uses UDP, so Vectra can report packets sent but cannot prove SlimeVR received them through a connection handshake. Recorded video clips can be added as camera sources and detached preview windows are available for alignment. OpenCV FFmpeg builds are used with network open/read timeouts when available; actual HTTPS/TLS support depends on the installed OpenCV video backend and the camera server certificate.

The camera sync monitor compares monotonic frame-arrival timestamps and reports inter-feed skew for active previews. This is a timing diagnostic, not genlock or hardware clock synchronization; camera exposure times and network transport latency are not corrected. Profiles are stored in the per-user Vectra configuration directory (`network_cameras.json`). URLs containing usernames or passwords are therefore stored locally in that file; use dedicated low-privilege camera credentials and protect your Windows user account. Encrypted credential storage is a follow-up security improvement.

## Remaining integration work

1. Hardware-timed synchronization, camera exposure controls, and per-camera person-lock UI
2. Anatomical IK, bone-length constraints, floor alignment, and production-grade orientation/IMU fusion
3. Validate VMC coordinate conventions against supported SlimeVR releases and expand calibration-aware full-body bone coverage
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

## Experimental Joy-Con IMU input

An initial optional HID reader is available on the `feature/joycon-imu` branch. On Windows, pair each Joy-Con in **Settings → Bluetooth & devices → Add device → Bluetooth**, then install the optional HID dependency with:

    python -m pip install -e ".[joycon]"

The provider discovers Nintendo Joy-Con L/R HID devices and the Inspector now includes a **Joy-Con IMU Setup** dialog for scanning, connecting, and monitoring raw accelerometer/gyroscope samples. This is an input foundation only: samples are currently raw controller-native counts, not calibrated degrees/second, world-space positions, or ready-to-use SlimeVR trackers. Factory calibration, stationary bias calibration, orientation fusion, body-part assignment, and validation against physical controllers are still required before enabling live tracker output. The existing SlimeVR VMC output remains separate and unchanged.
