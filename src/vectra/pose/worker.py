"""Background YOLO multi-camera pose inference worker."""
from __future__ import annotations
import threading
import time

from PySide6.QtCore import QThread, Signal

from vectra.pose.multicam import MultiCameraPoseEngine


class PoseTrackingWorker(QThread):
    """Consume the newest frame from each calibrated camera and emit fused skeletons."""
    pose_ready=Signal(object)
    error_occurred=Signal(str)
    status_changed=Signal(str)

    def __init__(self,engine: MultiCameraPoseEngine,parent=None,interval_ms: int = 33):
        super().__init__(parent)
        self.engine=engine
        self.interval_ms=max(10,int(interval_ms))
        self._lock=threading.Lock()
        self._frames={}
        self._versions={}
        self._received_at={}
        self.max_frame_age_seconds=0.5
        self._running=threading.Event()
        self._running.set()

    def submit_frame(self,camera_id: str,frame) -> None:
        """Thread-safe newest-frame mailbox; old frames are dropped to bound latency."""
        with self._lock:
            self._frames[camera_id]=frame
            self._versions[camera_id]=self._versions.get(camera_id,0)+1
            self._received_at[camera_id]=time.monotonic()

    def run(self) -> None:
        self.status_changed.emit("Loading YOLO pose model…")
        try:
            self.engine.estimator.load()
        except Exception as error:
            self.error_occurred.emit(str(error))
            return
        self.status_changed.emit("YOLO pose model ready · waiting for camera frames")
        processed={}
        while self._running.is_set():
            now=time.monotonic()
            with self._lock:
                fresh_ids = {
                    camera_id for camera_id, received_at in self._received_at.items()
                    if now - received_at <= self.max_frame_age_seconds
                }
                frames={camera_id:self._frames[camera_id] for camera_id in fresh_ids}
                versions={camera_id:self._versions[camera_id] for camera_id in fresh_ids}
            if len(frames)>=2 and versions!=processed:
                try:
                    result=self.engine.process_frames(frames)
                    result["timestamp"]=time.monotonic()
                    self.pose_ready.emit(result)
                    self.status_changed.emit(
                        f"Fused {len(result['joints_3d'])} joints from {len(result['selected_people'])} cameras"
                    )
                    processed=versions
                except Exception as error:
                    self.error_occurred.emit(f"Pose inference: {error}")
                    self.msleep(250)
            self.msleep(self.interval_ms)

    def stop(self) -> None:
        self._running.clear()
        if self.isRunning():
            self.wait(15000)
