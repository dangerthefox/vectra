"""OSC output for VR tracker protocols."""
from vectra.osc.streamer import OSCStreamer

__all__ = ["OSCStreamer"]

from vectra.osc.relay import SkeletonRelay

__all__ += ["SkeletonRelay"]
