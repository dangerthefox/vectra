"""SlimeVR input adapter using the VMC OSC protocol over UDP."""
from __future__ import annotations

import math

from pythonosc.udp_client import SimpleUDPClient


class SlimeVRVMCStreamer:
    """Send VMC skeleton data and assignable positional trackers to SlimeVR.

    SlimeVR's VMC receiver accepts /VMC/Ext/Tra/Pos messages and creates
    generic trackers which can be assigned in the SlimeVR UI. Bone messages
    carry local rotations; their XYZ values are not independent position
    trackers, so VECTRA sends body-part anchors separately as tracker messages.

    VMC uses Unity coordinates. VECTRA world positions are converted by
    negating Z, and quaternions use SlimeVR's VMC conversion (negate Z and W).
    UDP packet counts indicate sends, not confirmed server receipt.
    """

    TRACKER_NAMES = {
        "hip": "VECTRA Hip",
        "chest": "VECTRA Chest",
        "head": "VECTRA Head",
        "left_knee": "VECTRA Left Knee",
        "right_knee": "VECTRA Right Knee",
        "left_foot": "VECTRA Left Foot",
        "right_foot": "VECTRA Right Foot",
        "left_elbow": "VECTRA Left Elbow",
        "right_elbow": "VECTRA Right Elbow",
    }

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
        """Convert VECTRA Euler degrees [Z, X, Y] to VMC [x, y, z, w]."""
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

    @staticmethod
    def _vmc_quaternion(quaternion: list[float]) -> list[float]:
        """Convert [x, y, z, w] to SlimeVR's expected VMC wire convention."""
        return [float(quaternion[0]), float(quaternion[1]),
                -float(quaternion[2]), -float(quaternion[3])]

    @staticmethod
    def _valid_vector(value: list[float] | None) -> bool:
        return value is not None and len(value) == 3 and all(
            math.isfinite(float(component)) for component in value
        )

    def send_skeleton(
        self,
        joints: dict[str, list[float]],
        rotations: dict[str, list[float]] | None = None,
    ) -> int:
        if not self.enabled or not joints:
            return 0
        rotations = rotations or {}
        sent = 0

        root = joints.get("hip")
        if self._valid_vector(root):
            quaternion = self._vmc_quaternion(
                self._quaternion_from_euler(rotations.get("hip", [0.0, 0.0, 0.0]))
            )
            self._client.send_message(
                "/VMC/Ext/Root/Pos",
                ["root", float(root[0]), float(root[1]), -float(root[2]), *quaternion],
            )
            sent += 1

        # Publish camera-derived body anchors as independent SlimeVR trackers.
        # These are the positional sources the user can assign in SlimeVR.
        for joint, tracker_name in self.TRACKER_NAMES.items():
            position = joints.get(joint)
            if not self._valid_vector(position):
                continue
            quaternion = self._vmc_quaternion(
                self._quaternion_from_euler(rotations.get(joint, [0.0, 0.0, 0.0]))
            )
            self._client.send_message(
                "/VMC/Ext/Tra/Pos",
                [tracker_name, float(position[0]), float(position[1]),
                 -float(position[2]), *quaternion],
            )
            sent += 1

        # Bone messages communicate local rotations for SlimeVR's skeleton.
        bone_map = {
            "chest": ("Chest", "hip"),
            "head": ("Head", "chest"),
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
            if not self._valid_vector(position) or not self._valid_vector(parent_position):
                continue
            local_position = [
                float(position[i]) - float(parent_position[i]) for i in range(3)
            ]
            quaternion = self._vmc_quaternion(
                self._quaternion_from_euler(rotations.get(joint, [0.0, 0.0, 0.0]))
            )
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
        self._client.send_message(
            "/VMC/Ext/Root/Pos",
            ["root", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        )
        self._client.send_message("/VMC/Ext/T", [1.0])
        self._client.send_message("/VMC/Ext/OK", [1])
        self.packet_count += 3
        return 3
