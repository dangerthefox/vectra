"""Ultralytics YOLO-Pose adapter and deterministic synthetic pose source."""
from __future__ import annotations
from dataclasses import dataclass
import math
import time
import numpy as np
from pathlib import Path

from vectra.pose.model_assets import ensure_yolo11n_pose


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
        model_path = Path(self.model_name).expanduser()
        if not model_path.is_file() and model_path.name == "yolo11n-pose.pt":
            ensure_yolo11n_pose(model_path)
        self._model = YOLO(str(model_path) if model_path.is_file() else self.model_name)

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
