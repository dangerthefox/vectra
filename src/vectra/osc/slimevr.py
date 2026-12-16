"""SlimeVR input adapter using the VMC OSC protocol over UDP."""
from __future__ import annotations

import math
from pythonosc.udp_client import SimpleUDPClient


class SlimeVRVMCStreamer:
    """Send VMC root and humanoid-bone transforms to SlimeVR Server.

    SlimeVR's VMC input is UDP/OSC. The default input port is 39540; UDP has no
    connection handshake, so packet counts indicate sends, not server receipt.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 39540) -> None:
        self.host = str(host).strip() or "127.0.0.1"
        self.port = int(port)
        if not 1 <= self.port <= 65535:
            raise ValueError("VMC port must be between 1 and 65535.")
        self._client = SimpleUDPClient(self.host, self.port)
        self.enabled = False
        self.packet_count = 0

    @staticmethod
    def _quaternion_from_euler(rotation: list[float]) -> list[float]:
        """Convert XYZ Euler degrees to an OSC quaternion [x, y, z, w]."""
        # Vectra's solver stores rotations as [Z, X, Y] degrees.
        z, x, y = (math.radians(float(v)) * 0.5 for v in rotation[:3])
        cx, sx = math.cos(x), math.sin(x)
        cy, sy = math.cos(y), math.sin(y)
        cz, sz = math.cos(z), math.sin(z)
        return [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ]

    def send_skeleton(self, joints: dict[str, list[float]],
                      rotations: dict[str, list[float]] | None = None) -> int:
        if not self.enabled or not joints:
            return 0
        rotations = rotations or {}
        sent = 0
        root = joints.get("hip")
        if root is not None and len(root) == 3:
            self._client.send_message(
                "/VMC/Ext/Root/Pos",
                ["root", *[float(v) for v in root],
                 *self._quaternion_from_euler(rotations.get("hip", [0.0, 0.0, 0.0]))],
            )
            sent += 1

        # VMC humanoid bone names. Vectra's available tracker anchors are sent
        # as named bones; missing anatomical joints are intentionally omitted.
        bone_map = {
            "chest": ("Chest", "hip"), "head": ("Head", "chest"),
            "left_shoulder": ("LeftUpperArm", "chest"),
            "right_shoulder": ("RightUpperArm", "chest"),
            "left_elbow": ("LeftLowerArm", "left_shoulder"),
            "right_elbow": ("RightLowerArm", "right_shoulder"),
            "left_hand": ("LeftHand", "left_elbow"),
            "right_hand": ("RightHand", "right_elbow"),
            "left_knee": ("LeftUpperLeg", "hip"),
            "right_knee": ("RightUpperLeg", "hip"),
            "left_foot": ("LeftLowerLeg", "left_knee"),
            "right_foot": ("RightLowerLeg", "right_knee"),
        }
        for joint, (bone, parent) in bone_map.items():
            position = joints.get(joint)
            parent_position = joints.get(parent)
            if position is None or parent_position is None or len(position) != 3 or len(parent_position) != 3:
                continue
            local_position = [float(position[i]) - float(parent_position[i]) for i in range(3)]
            quaternion = self._quaternion_from_euler(rotations.get(joint, [0.0, 0.0, 0.0]))
            self._client.send_message(
                "/VMC/Ext/Bone/Pos",
                [bone, *local_position, *quaternion],
            )
            sent += 1
        if sent:
            self._client.send_message("/VMC/Ext/T", [1.0])
            self._client.send_message("/VMC/Ext/OK", [1])
            sent += 2
        self.packet_count += sent
        return sent

    def send_zero(self) -> int:
        if not self.enabled:
            return 0
        self._client.send_message("/VMC/Ext/Root/Pos", ["root", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self._client.send_message("/VMC/Ext/T", [1.0])
        self._client.send_message("/VMC/Ext/OK", [1])
        self.packet_count += 3
        return 3
