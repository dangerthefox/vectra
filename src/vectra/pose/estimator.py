"""Pose detection backends: YOLO-Pose, MediaPipe, a generic COCO-17 adapter,
and a deterministic synthetic source. All backends implement the same
PoseModel protocol (`infer(frame) -> list[PoseResult]`) used by
MultiCameraPoseEngine, and every PoseResult carries 17 COCO-ordered pixel
keypoints regardless of which model produced them.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import math
import time
import numpy as np

from vectra.skeleton.solver import COCO_KEYPOINTS

# MediaPipe BlazePose landmark index for each COCO-17 joint, in COCO order.
# BlazePose has no direct left/right-ear-only point beyond this pair, and no
# separate per-eye-only index distinct from the ones used here; the rest of
# its 33 landmarks (mouth, fingers, heels, foot index) have no COCO-17
# counterpart and are dropped.
_BLAZEPOSE_TO_COCO17 = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
assert len(_BLAZEPOSE_TO_COCO17) == len(COCO_KEYPOINTS) == 17


def coco17_from_blazepose(landmarks: np.ndarray) -> np.ndarray:
    """Reorder MediaPipe's 33 BlazePose landmarks into 17 COCO-ordered keypoints.

    `landmarks` must be shape (33, 3): pixel x, pixel y, and a visibility or
    presence score in [0, 1] per point (MediaPipe's own `.visibility` field is
    already such a score). Returns an (17, 3) array in COCO_KEYPOINTS order.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (33, 3):
        raise ValueError(f"Expected 33 BlazePose landmarks of (x, y, score); got shape {points.shape}.")
    return points[list(_BLAZEPOSE_TO_COCO17)]


@dataclass(frozen=True, slots=True)
class PoseResult:
    """One detected person with COCO-17 pixel keypoints and optional metric world landmarks."""
    keypoints: np.ndarray
    confidence: float
    person_id: int = 0
    bbox: tuple[float,float,float,float] | None = None
    world_keypoints: np.ndarray | None = None


class PoseEstimator:
    """Lazy YOLO-Pose wrapper; importing Vectra does not require Ultralytics."""
    def __init__(self, model: str = "yolo11n-pose.pt", device: str | None = None,
                 confidence: float = 0.35) -> None:
        self.model_name, self.device, self.confidence = model, device, confidence
        self._model = None

    def load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError("Install pose support with: python -m pip install -e '.[pose]'") from error
        self._model = YOLO(self.model_name)

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        if self._model is None:
            self.load()
        results = self._model.predict(frame, conf=self.confidence, device=self.device, verbose=False)
        output = []
        for result in results:
            if result.keypoints is None or result.keypoints.xy is None:
                continue
            xy = result.keypoints.xy.cpu().numpy()
            conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else np.ones(xy.shape[:2])
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else [None] * len(xy)
            for index, points in enumerate(xy):
                scores = conf[index]
                output.append(PoseResult(np.column_stack((points, scores)), float(np.mean(scores)), index,
                                         tuple(map(float, boxes[index])) if boxes[index] is not None else None))
        return output


class MediaPipePoseEstimator:
    """Google MediaPipe Pose (BlazePose) adapter.

    Single-person only: MediaPipe's classic Pose solution tracks one subject
    per stream. Run one estimator instance per camera when using this backend
    with multiple cameras, the same way one YOLO estimator instance is shared
    across cameras but MediaPipe's internal tracker state is not.

    Lighter than YOLO-Pose and a good fit for machines without a GPU; it
    trades off multi-person detection to get there.
    """
    def __init__(self, model_complexity: int = 1, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5) -> None:
        if model_complexity not in (0, 1, 2):
            raise ValueError("MediaPipe model_complexity must be 0 (lite), 1 (full), or 2 (heavy).")
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._pose = None

    def load(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as error:
            raise RuntimeError(
                "Install MediaPipe pose support with: python -m pip install -e '.[pose-mediapipe]'"
            ) from error
        # This adapter uses the legacy Solutions API. Newer MediaPipe
        # releases may install successfully while omitting mp.solutions.
        solutions = getattr(mp, "solutions", None)
        pose_module = getattr(solutions, "pose", None) if solutions is not None else None
        pose_factory = getattr(pose_module, "Pose", None) if pose_module is not None else None
        if pose_factory is None:
            raise RuntimeError(
                "This VECTRA backend requires MediaPipe's legacy Solutions API "
                "(mp.solutions.pose), which is missing from the installed package. "
                "Install a compatible version with: "
                "python -m pip install --force-reinstall mediapipe==0.10.21 numpy<2 "
                "then restart VECTRA."
            )
        self._pose = pose_factory(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        import cv2
        if self._pose is None:
            self.load()
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return []
        landmarks = np.array(
            [[point.x * width, point.y * height, point.visibility] for point in result.pose_landmarks.landmark],
            dtype=np.float64,
        )
        keypoints = coco17_from_blazepose(landmarks)
        confidence = float(np.mean(keypoints[:, 2]))
        xs, ys = keypoints[:, 0], keypoints[:, 1]
        bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        world_keypoints = None
        if result.pose_world_landmarks:
            world_points = np.array(
                [[point.x, point.y, point.z] for point in result.pose_world_landmarks.landmark],
                dtype=np.float64,
            )
            world_keypoints = world_points[list(_BLAZEPOSE_TO_COCO17)]
        return [PoseResult(keypoints, confidence, 0, bbox, world_keypoints)]

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None


class CallablePoseEstimator:
    """Adapter for any other COCO-17 pose model (RTMPose, HRNet, ViTPose,
    AlphaPose, a custom ONNX/TensorRT export, and similar) behind a plain
    function, so it can be used anywhere a PoseModel is expected.

    These frameworks differ too much in preprocessing, exported format, and
    runtime (ONNX Runtime, TensorRT, a research codebase's own loader) to
    wrap generically and correctly; a wrapper that guessed at that would be
    more likely to silently mis-track than to help. This adapter instead
    takes a `detect` callable you provide that already runs your chosen
    model and returns its raw per-person detections, and does the one part
    that is generic and worth sharing: validating and reshaping the output
    into Vectra's PoseResult contract so mistakes surface immediately instead
    of as a confusing downstream triangulation failure.

    `detect(frame)` must return a list of (keypoints, confidence) pairs,
    where keypoints is anything array-like of shape (17, 2) or (17, 3) in
    COCO_KEYPOINTS order (vectra.skeleton.solver.COCO_KEYPOINTS), in pixel
    coordinates. If keypoints has no third column, every point uses
    `confidence` as its per-joint score.
    """
    def __init__(self, detect: Callable[[np.ndarray], list[tuple[np.ndarray, float]]]) -> None:
        self.detect = detect

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        detections = self.detect(frame)
        output = []
        for index, (keypoints, confidence) in enumerate(detections):
            points = np.asarray(keypoints, dtype=np.float64)
            if points.shape == (17, 2):
                score = float(np.clip(confidence, 0.0, 1.0))
                points = np.column_stack((points, np.full(17, score)))
            elif points.shape != (17, 3):
                raise ValueError(
                    f"detect() must return (17, 2) or (17, 3) COCO-17 keypoints per person; got {points.shape}."
                )
            if not np.all(np.isfinite(points)):
                raise ValueError("detect() returned non-finite keypoints.")
            output.append(PoseResult(points, float(np.clip(confidence, 0.0, 1.0)), index))
        return output


class SyntheticPoseSource:
    """Repeatable animated 17-joint human skeleton for no-camera pipeline testing."""
    def __init__(self, width: int = 1280, height: int = 720, fps: float = 30.0) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.started = time.monotonic()

    def frame(self, timestamp: float | None = None) -> tuple[np.ndarray, PoseResult]:
        import cv2
        t = (time.monotonic() if timestamp is None else timestamp) - self.started
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        image[:] = (18, 22, 30)
        cx, top = self.width * .5 + 70 * math.sin(t * .8), self.height * .16
        s = self.height * .001
        pts = np.array([
            [cx, top+0*s],[cx-8*s,top-5*s],[cx+8*s,top-5*s],[cx-15*s,top],[cx+15*s,top],
            [cx-35*s,top+55*s],[cx+35*s,top+55*s],[cx-55*s,top+115*s],[cx+55*s,top+115*s],
            [cx-62*s,top+175*s],[cx+62*s,top+175*s],[cx-22*s,top+180*s],[cx+22*s,top+180*s],
            [cx-25*s,top+285*s+18*math.sin(t*2)],[cx+25*s,top+285*s-18*math.sin(t*2)],
            [cx-30*s,top+390*s+35*math.sin(t*2)],[cx+30*s,top+390*s-35*math.sin(t*2)]
        ], dtype=float)
        pts[:,0] = np.clip(pts[:,0], 1, self.width-2); pts[:,1] = np.clip(pts[:,1], 1, self.height-2)
        for a,b in ((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)):
            cv2.line(image, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (115,105,255), 4, cv2.LINE_AA)
        for x,y in pts:
            cv2.circle(image,(int(x),int(y)),6,(90,220,255),-1,cv2.LINE_AA)
        cv2.putText(image,"VECTRA SYNTHETIC TRACKING SOURCE",(24,38),cv2.FONT_HERSHEY_SIMPLEX,.65,(190,195,210),1,cv2.LINE_AA)
        return image, PoseResult(np.column_stack((pts,np.full(17,.98))), .98, 1)
