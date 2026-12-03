"""UDP OSC output for VRChat tracker positions and rotations."""
from __future__ import annotations
from pythonosc.udp_client import SimpleUDPClient

TRACKER_IDS = {"hip":1,"chest":2,"left_knee":3,"right_knee":4,"left_foot":5,"right_foot":6,"left_elbow":7,"right_elbow":8}

class OSCStreamer:
    """Send VRChat-compatible tracker packets over UDP."""
    def __init__(self, host: str = "127.0.0.1", port: int = 9000) -> None:
        self.host, self.port = host, int(port)
        if not 1 <= self.port <= 65535:
            raise ValueError("OSC port must be between 1 and 65535.")
        self._client = SimpleUDPClient(self.host, self.port)
        self.enabled = False
        self.packet_count = 0

    def send_skeleton(self, joints: dict[str,list[float]], rotations: dict[str,list[float]] | None = None) -> int:
        if not self.enabled:
            return 0
        sent = 0
        rotations = rotations or {}
        for name, tracker_id in TRACKER_IDS.items():
            if name not in joints:
                continue
            position = joints[name]
            if len(position) != 3:
                continue
            self._client.send_message(f"/tracking/trackers/{tracker_id}/position", [float(v) for v in position])
            self._client.send_message(f"/tracking/trackers/{tracker_id}/rotation", [float(v) for v in rotations.get(name, [0.0,0.0,0.0])])
            sent += 2
        self.packet_count += sent
        return sent

    def send_zero(self) -> int:
        sent = 0
        for tracker_id in TRACKER_IDS.values():
            self._client.send_message(f"/tracking/trackers/{tracker_id}/position", [0.0,0.0,0.0])
            self._client.send_message(f"/tracking/trackers/{tracker_id}/rotation", [0.0,0.0,0.0])
            sent += 2
        self.packet_count += sent
        return sent
