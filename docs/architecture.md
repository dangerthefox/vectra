# Vectra architecture

## Principles

- Keep device I/O, calibration, inference, geometry, transport, and presentation independent.
- Make coordinate conventions explicit at subsystem boundaries.
- Timestamp observations at acquisition and preserve timestamps through fusion.
- Treat confidence and validity as first-class data; missing joints must never silently become valid measurements.
- Keep live OSC output gated until calibration and a fresh fused pose are valid.
- Give every camera, worker, socket, and recording handle an explicit shutdown path.

## Planned package boundaries

| Package | Responsibility |
| --- | --- |
| cameras | USB/IP/RTSP/DroidCam capture, timestamps, synchronization, reconnect |
| calibration | ChArUco board generation, intrinsics, extrinsics, profile persistence |
| pose | Per-frame inference (YOLO-Pose, MediaPipe Pose, or a user-supplied COCO-17 model via `CallablePoseEstimator`), keypoint confidence, person identity |
| fusion | Projection matrices, epipolar checks, weighted DLT triangulation |
| skeleton | COCO-to-FBT mapping, anatomical constraints, Unity coordinate conversion |
| filters | One-Euro filtering, velocity rejection, occlusion hold, floor constraints |
| imu | Optional UDP sensor bridge and orientation fusion |
| osc | VRChat/Resonite/SlimeVR output, relay, packet diagnostics |
| recording | Take capture, playback, timeline, JSON/CSV/BVH export |
| ui | Qt desktop workspace and detachable camera windows |

## Implementation sequence

The initial foundation establishes application packaging, configuration, logging, a dark Qt workspace, and local-camera discovery. The camera workspace now supports background-thread live previews. The calibration package provides ChArUco board configuration, per-frame corner collection, intrinsic solving, and JSON-serializable camera profiles. Next, add board generation and a guided calibration UI, then multi-camera extrinsics and profile persistence. Keep each subsystem independently testable, with geometry and coordinate-transform tests before enabling live tracker output.
