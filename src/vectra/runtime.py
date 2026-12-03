"""End-to-end synthetic tracking runtime used for smoke testing and demos."""
from __future__ import annotations
import math
import time
import numpy as np
from vectra.filters.one_euro import FilteredSkeleton
from vectra.osc.streamer import OSCStreamer
from vectra.recording.recorder import MotionRecorder
from vectra.osc.relay import SkeletonRelay

class DemoTrackingRuntime:
    """Generate a moving 3D FBT skeleton through filters, recording and OSC output."""
    def __init__(self) -> None:
        self.filters=FilteredSkeleton(); self.recorder=MotionRecorder(); self.osc=OSCStreamer(); self.relay=SkeletonRelay()
        self.started=time.monotonic(); self.frames=0; self.last_joints={}

    def update(self, timestamp: float | None = None) -> dict[str,list[float]]:
        t=(time.monotonic() if timestamp is None else timestamp)-self.started
        sway=.12*math.sin(t*1.4); step=.08*math.sin(t*3.2)
        raw={
          "hip":[sway,1.0,2.0],"chest":[sway,1.48,2.0],"head":[sway,1.78,2.0],
          "left_knee":[sway-.14,.52+step,2.0],"right_knee":[sway+.14,.52-step,2.0],
          "left_foot":[sway-.14,.08+max(0,step),2.0],"right_foot":[sway+.14,.08+max(0,-step),2.0],
          "left_elbow":[sway-.38,1.18,2.0],"right_elbow":[sway+.38,1.18,2.0],
        }
        joints=self.filters.update(raw,time.monotonic() if timestamp is None else timestamp)
        self.last_joints=joints; self.frames+=1
        self.recorder.write(joints,time.monotonic() if timestamp is None else timestamp)
        self.osc.send_skeleton(joints)
        if self.relay.running:
            self.relay.publish(joints, time.monotonic() if timestamp is None else timestamp)
        return joints

    def reset(self) -> None:
        self.filters.reset(); self.osc.send_zero()

    def close(self) -> None:
        self.recorder.stop(); self.osc.enabled=False; self.relay.close()
