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

RTMPOSE_MODULES = (("MMPose", "mmpose"), ("MMEngine", "mmengine"), ("MMCV", "mmcv"))


def missing_rtmpose_dependencies() -> list[str]:
    """Return the OpenMMLab modules absent from the active Python environment."""
    import importlib.util

    missing = []
    for label, module_name in RTMPOSE_MODULES:
        try:
            available = importlib.util.find_spec(module_name) is not None
        except (ImportError, ValueError):
            available = False
        if not available:
            missing.append(label)
    return missing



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
    """One detected person with COCO-17 pixel keypoints and confidence."""
    keypoints: np.ndarray
    confidence: float
    person_id: int = 0
    bbox: tuple[float,float,float,float] | None = None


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
    """MediaPipe PoseLandmarker Tasks API adapter (Lite, Full, or Heavy).

    The legacy mp.solutions API was removed from MediaPipe 0.10.30. This
    implementation uses the supported Tasks API and downloads the selected
    .task model into Vectra's user cache on first use.
    """

    MODEL_VARIANTS = {
        0: ("lite", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"),
        1: ("full", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"),
        2: ("heavy", "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"),
    }

    def __init__(self, model_complexity: int = 1, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5, model_path: str | None = None) -> None:
        if model_complexity not in (0, 1, 2):
            raise ValueError("MediaPipe model_complexity must be 0 (lite), 1 (full), or 2 (heavy).")
        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.model_path = model_path
        self._landmarker = None

    def _ensure_model(self):
        from pathlib import Path
        import urllib.request
        from platformdirs import user_cache_dir

        variant, url = self.MODEL_VARIANTS[self.model_complexity]
        path = Path(self.model_path) if self.model_path else (
            Path(user_cache_dir("Vectra")) / "mediapipe" / f"pose_landmarker_{variant}.task"
        )
        if path.is_file() and path.stat().st_size > 1_000_000:
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "Vectra-Pose-Model"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response, temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if temporary.stat().st_size < 1_000_000:
                raise OSError("MediaPipe pose model download was incomplete.")
            temporary.replace(path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return path

    def load(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as error:
            raise RuntimeError(
                "Install MediaPipe Tasks with: python -m pip install -e '.[pose-mediapipe]'"
            ) from error

        model_path = self._ensure_model()
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._mp = mp

    def infer(self, frame: np.ndarray) -> list[PoseResult]:
        import cv2
        if self._landmarker is None:
            self.load()
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.pose_landmarks:
            return []
        landmarks = np.array(
            [[point.x * width, point.y * height,
              float(point.visibility if point.visibility is not None else point.presence or 0.0)]
             for point in result.pose_landmarks[0]],
            dtype=np.float64,
        )
        keypoints = coco17_from_blazepose(landmarks)
        confidence = float(np.mean(keypoints[:, 2]))
        xs, ys = keypoints[:, 0], keypoints[:, 1]
        bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
        return [PoseResult(keypoints, confidence, 0, bbox)]

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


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


class RTMPoseEstimator:
    """RTMPose adapter backed by MMPoseInferencer's human model alias."""
    def __init__(self, device="cpu", score_threshold=0.25):
        self.device, self.score_threshold, self._inferencer = device, score_threshold, None

    def load(self):
        missing = missing_rtmpose_dependencies()
        if missing:
            names = ", ".join(missing)
            raise RuntimeError(
                f"RTMPose is unavailable in this Python environment: missing {names}. "
                "Install a compatible OpenMMLab MMPose, MMEngine and MMCV stack, "
                "or choose YOLO11 / MediaPipe in Pose Model Manager."
            )
        try:
            from mmpose.apis import MMPoseInferencer
        except ImportError as error:
            raise RuntimeError(
                "The OpenMMLab packages are present but MMPose could not import them. "
                "Check the PyTorch/MMCV compatibility matrix in the official MMPose guide."
            ) from error
        self._inferencer = MMPoseInferencer(pose2d="human", device=self.device)

    def infer(self, frame):
        if self._inferencer is None:
            self.load()
        result = next(self._inferencer(frame, return_vis=False))
        predictions = result.get("predictions", [])
        people = predictions[0] if predictions and isinstance(predictions[0], list) else predictions
        output = []
        for index, person in enumerate(people):
            xy = np.asarray(person.get("keypoints", []), dtype=np.float64)
            scores = np.asarray(person.get("keypoint_scores", []), dtype=np.float64).reshape(-1)
            if xy.shape != (17, 2):
                continue
            if scores.shape != (17,):
                scores = np.full(17, float(person.get("bbox_score", 1.0)))
            scores = np.clip(scores, 0.0, 1.0)
            confidence = float(np.mean(scores))
            if confidence < self.score_threshold:
                continue
            bbox_data = person.get("bbox")
            bbox = tuple(map(float, np.asarray(bbox_data).reshape(-1)[:4])) if bbox_data is not None else None
            output.append(PoseResult(np.column_stack((xy, scores)), confidence, index, bbox))
        return output

    def close(self):
        self._inferencer = None


class RFDETRKeypointEstimator:
    """Roboflow RF-DETR Keypoint COCO-17 preview adapter."""
    def __init__(self, score_threshold=0.35):
        self.score_threshold, self._model = score_threshold, None

    def load(self):
        try:
            from rfdetr import RFDETRKeypointPreview
        except ImportError as error:
            raise RuntimeError("Install RF-DETR support with: python -m pip install -e '.[pose-rfdetr]'") from error
        self._model = RFDETRKeypointPreview()

    def infer(self, frame):
        import cv2
        if self._model is None:
            self.load()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        prediction = self._model.predict(rgb, threshold=self.score_threshold)
        xy = np.asarray(prediction.xy, dtype=np.float64)
        scores = np.asarray(prediction.keypoint_confidence, dtype=np.float64)
        detection_scores = np.asarray(prediction.detection_confidence, dtype=np.float64).reshape(-1)
        data = getattr(prediction, "data", {}) or {}
        boxes = data.get("xyxy")
        output = []
        for index in range(len(xy)):
            if xy[index].shape != (17, 2):
                continue
            joint_scores = np.clip(scores[index], 0.0, 1.0)
            confidence = float(detection_scores[index]) if index < len(detection_scores) else float(np.mean(joint_scores))
            bbox = tuple(map(float, np.asarray(boxes[index]).reshape(-1)[:4])) if boxes is not None else None
            output.append(PoseResult(np.column_stack((xy[index], joint_scores)), confidence, index, bbox))
        return output

    def close(self):
        self._model = None


class OpenPoseEstimator:
    """OpenPose pyopenpose adapter mapping BODY_25 joints to COCO-17."""
    BODY25_TO_COCO17 = (0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11)

    def __init__(self, model_folder="models/openpose"):
        self.model_folder, self._wrapper, self._datum_type = model_folder, None, None

    def load(self):
        try:
            import pyopenpose as op
        except ImportError as error:
            raise RuntimeError("OpenPose Python bindings (pyopenpose) were not found. Build OpenPose with BUILD_PYTHON enabled and configure its Python module path.") from error
        self._wrapper = op.WrapperPython()
        self._wrapper.configure({"model_folder": self.model_folder, "model_pose": "BODY_25"})
        self._wrapper.start()
        self._datum_type = op.Datum

    def infer(self, frame):
        if self._wrapper is None:
            self.load()
        datum = self._datum_type()
        datum.cvInputData = frame
        self._wrapper.emplaceAndPop([datum])
        people = datum.poseKeypoints
        if people is None:
            return []
        output = []
        for index, body in enumerate(people):
            body = np.asarray(body, dtype=np.float64)
            if body.ndim != 2 or body.shape[0] < 25 or body.shape[1] < 3:
                continue
            points = body[list(self.BODY25_TO_COCO17), :3]
            confidence = float(np.mean(points[:, 2]))
            visible = points[:, 2] > 0
            bbox = None
            if np.any(visible):
                bbox = (float(points[visible, 0].min()), float(points[visible, 1].min()), float(points[visible, 0].max()), float(points[visible, 1].max()))
            output.append(PoseResult(points, confidence, index, bbox))
        return output

    def close(self):
        self._wrapper = None
