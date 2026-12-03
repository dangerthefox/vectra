# Vectra

**Vectra** is a desktop motion-capture studio for real-time multi-camera 3D full-body pose tracking and VR integration.

The project is being built in deliberate, testable stages. The foundation includes the Python desktop workspace, local camera discovery and threaded live previews, plus the ChArUco intrinsic-calibration core. Phase 2 is underway: printable calibration-board generation and versioned multi-camera calibration-profile persistence are in place; the guided wizard and extrinsic solver are the next pieces.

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

Install optional YOLO pose inference when ready:

    python -m pip install -e ".[pose]"

## Current workspace

- Project explorer and workspace navigation
- Camera workspace with local USB/UVC discovery, RTSP/RTSPS/HTTP/HTTPS network streams, saved profiles, and recorded-video clip sources
- Detachable camera preview windows and a live per-camera ChArUco intrinsic calibration wizard
- ChArUco board configuration, observation collection, and intrinsic calibration solver
- Printable ChArUco board image generation
- Versioned JSON persistence for per-camera intrinsic calibration profiles
- Central 3D viewport foundation
- Calibrated multi-camera YOLO-Pose reconstruction, confidence-weighted DLT triangulation, COCO-to-FBT mapping, and One-Euro filtering
- VRChat OSC tracker output, optional local HTTP skeleton relay for game clients, IMU UDP input, and JSONL/CSV/BVH take recording/playback
- Inspector panels for session, calibration, tracking, and OSC
- Dark studio theme and centralized application settings
- Structured logging and initial automated tests

Local camera discovery uses OpenCV and may take a few seconds while checking device indices. Select **Start Preview** on a discovered device to open a live feed. Use **Add Network Camera** to enter only the camera name and direct stream URL. For HTTPS MJPEG streams, Vectra automatically fetches the server's TLS certificate, calculates its SHA-256 fingerprint, and saves the pin with the profile; no manual fingerprint entry is needed. This is trust-on-first-use, so add cameras only on a network where you trust the camera endpoint. HTTPS fingerprint-pinned previews currently support multipart MJPEG streams; Vectra checks the pinned TLS peer certificate before accepting frames. Saved profiles reload on later launches. Network feeds retry after failures with an interruptible exponential backoff (1–15 seconds). The ChArUco wizard captures live board views and saves per-camera intrinsics; shared-board extrinsics and calibrated projection matrices are available in the calibration API. The demo tracking button drives a synthetic skeleton through the viewport, filter, recorder, and optional OSC/HTTP outputs. Recorded video clips can also be added as camera sources. OpenCV FFmpeg builds are used with network open/read timeouts when available; actual HTTPS/TLS support depends on the installed OpenCV video backend and the camera server certificate.\n\nThe camera sync monitor compares monotonic frame-arrival timestamps and reports inter-feed skew for active previews. This is a timing diagnostic, not genlock or hardware clock synchronization; camera exposure times and network transport latency are not corrected. Profiles are stored in the per-user Vectra configuration directory (`network_cameras.json`). URLs containing usernames or passwords are therefore stored locally in that file; use dedicated low-privilege camera credentials and protect your Windows user account. Encrypted credential storage is a follow-up security improvement.

## Planned subsystems

1. Hardware-grade camera synchronization and detachable preview windows
2. Guided ChArUco calibration UI and synchronized multi-camera extrinsics
3. Per-camera 2D pose inference and person selection
4. Confidence-weighted multi-view triangulation and 3D skeleton solving
5. Filtering, anatomical constraints, floor alignment, and optional IMU fusion
6. OSC output for VRChat, Resonite, and SlimeVR plus a custom data relay
7. Motion recording, playback, and BVH/CSV/JSON export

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

The supplied Vectra logo and workspace reference are intended to live in assets/branding/. They will be integrated after verifying the uploaded image formats and dimensions.


## Game relay

Enable **Roblox / HTTP JSON relay** in the inspector to publish the latest tracker positions at `http://127.0.0.1:8765/skeleton`. The relay binds to loopback by default and is intended for local testing; it has no authentication, so do not expose it directly to the public internet. See [the Roblox HttpService example](docs/roblox_http_client.server.luau) for a simple rig-part consumer. For multi-machine access, use a secured network tunnel or authenticated HTTPS reverse proxy.
