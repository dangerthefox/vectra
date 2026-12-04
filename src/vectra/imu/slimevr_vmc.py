"""SlimeVR VMC OSC output receiver.

SlimeVR Server can stream computed tracker and humanoid-bone poses using the
Virtual Motion Capture (VMC) OSC protocol. Vectra listens for that output on
UDP rather than expecting the unrelated JSON packet format used by the legacy
IMU bridge.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import math
import threading
import time
from typing import Any

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import BlockingOSCUDPServer


class SlimeVRVMCReceiver:
    """Receive SlimeVR's VMC OSC output and expose thread-safe pose snapshots."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 39539,
        stale_after_s: float = 3.0,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.stale_after_s = float(stale_after_s)
        if not 1 <= self.port <= 65535:
            raise ValueError("VMC listen port must be between 1 and 65535.")
        if self.stale_after_s <= 0:
            raise ValueError("stale_after_s must be positive.")
        self._lock = threading.RLock()
        self._server: BlockingOSCUDPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._packet_times: deque[float] = deque(maxlen=512)
        self._last_packet_at: float | None = None
        self._packets_received = 0
        self._trackers: dict[str, dict[str, Any]] = {}
        self._bones: dict[str, dict[str, Any]] = {}
        self._server_time_s: float | None = None
        self._skeleton_present = False
        self._orientation_reference: dict[str, tuple[float, float, float, float]] = {}

    @property
    def running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    @property
    def address(self) -> tuple[str, int]:
        if self._server is None:
            return self.host, self.port
        return self._server.server_address[0], int(self._server.server_address[1])

    def start(self) -> tuple[str, int]:
        """Bind the UDP listener and start its receive thread."""
        with self._lock:
            if self.running:
                return self.address
            dispatcher = Dispatcher()
            for path in (
                "/VMC/Ext/T",
                "/VMC/Ext/OK",
                "/VMC/Ext/Tra/Pos",
                "/VMC/Ext/Hmd/Pos",
                "/VMC/Ext/Con/Pos",
                "/VMC/Ext/Bone/Pos",
            ):
                dispatcher.map(path, self._on_osc_message)
            server = BlockingOSCUDPServer((self.host, self.port), dispatcher)
            server.timeout = 0.25
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self._serve,
                args=(server, stop_event),
                name="Vectra-SlimeVR-VMC",
                daemon=True,
            )
            self._server = server
            self._thread = thread
            self._stop_event = stop_event
            try:
                thread.start()
            except Exception:
                self._server = None
                self._thread = None
                self._stop_event = None
                server.server_close()
                raise
            return self.address

    @staticmethod
    def _serve(server: BlockingOSCUDPServer, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            server.handle_request()

    def _on_osc_message(self, address: str, *args: Any) -> None:
        self.handle_message(address, *args)

    def handle_message(self, address: str, *args: Any) -> bool:
        """Validate and store one VMC message. Public to keep parsing testable."""
        now = time.monotonic()
        if address == "/VMC/Ext/T":
            if not args:
                return False
            try:
                server_time = float(args[0])
            except (TypeError, ValueError):
                return False
            if not math.isfinite(server_time):
                return False
            with self._lock:
                self._record_packet(now)
                self._server_time_s = server_time
            return True

        if address == "/VMC/Ext/OK":
            try:
                skeleton_present = bool(args and int(args[0]) != 0)
            except (TypeError, ValueError):
                return False
            with self._lock:
                self._record_packet(now)
                self._skeleton_present = skeleton_present
            return True

        if address not in (
            "/VMC/Ext/Tra/Pos",
            "/VMC/Ext/Hmd/Pos",
            "/VMC/Ext/Con/Pos",
            "/VMC/Ext/Bone/Pos",
        ):
            return False
        if len(args) < 8 or not isinstance(args[0], str):
            return False
        name = args[0].strip()
        if not name:
            return False
        try:
            values = tuple(float(value) for value in args[1:8])
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(value) for value in values):
            return False
        position = values[:3]
        quaternion = values[3:7]  # VMC order is x, y, z, w.
        norm = math.sqrt(sum(component * component for component in quaternion))
        if norm < 1e-8:
            return False
        # VMC poses are already expressed in Unity coordinates. Vectra's
        # camera-derived FBT positions are also converted to Unity axes, so
        # keep the VMC quaternion unchanged rather than converting it back to
        # SlimeVR's internal right-handed coordinate system.
        quaternion = tuple(component / norm for component in quaternion)
        pose = {
            "position": position,
            "quaternion_xyzw": quaternion,
            "euler_ypr_deg": self._quaternion_to_ypr(quaternion),
            "received_at": now,
            "kind": "bone" if address.endswith("/Bone/Pos") else "tracker",
        }
        with self._lock:
            self._record_packet(now)
            target = self._bones if pose["kind"] == "bone" else self._trackers
            target[name] = pose
        return True

    def _record_packet(self, now: float) -> None:
        self._last_packet_at = now
        self._packets_received += 1
        self._packet_times.append(now)

    @staticmethod
    def _quaternion_to_ypr(
        quaternion_xyzw: tuple[float, float, float, float],
    ) -> tuple[float, float, float]:
        """Convert an x/y/z/w quaternion to yaw, pitch, roll in degrees."""
        x, y, z, w = quaternion_xyzw
        sin_pitch = 2.0 * (w * x - z * y)
        pitch = math.copysign(math.pi / 2.0, sin_pitch) if abs(sin_pitch) >= 1.0 else math.asin(sin_pitch)
        yaw = math.atan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y))
        roll = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (x * x + z * z))
        return tuple(math.degrees(value) for value in (yaw, pitch, roll))

    @staticmethod
    def _normalize_tracker_name(name: str) -> str:
        return "".join(character for character in name.casefold() if character.isalnum())

    @classmethod
    def map_tracker_name(cls, name: str) -> str | None:
        """Map common SlimeVR labels to Vectra's existing FBT tracker keys."""
        normalized = cls._normalize_tracker_name(name)
        # SlimeVR's humanoid output uses URI-like names such as
        # "human://LEFT_KNEE". Normalize away that namespace before aliases.
        if normalized.startswith("human"):
            normalized = normalized[len("human"):]
        if normalized.startswith("tracker"):
            normalized = normalized[len("tracker"):]
        if normalized.endswith("tracker"):
            normalized = normalized[:-len("tracker")]
        aliases = {
            "waist": "hip", "hip": "hip", "hips": "hip", "pelvis": "hip",
            "chest": "chest", "upperchest": "chest", "torso": "chest",
            "leftknee": "left_knee", "kneel": "left_knee",
            "leftupperleg": "left_knee", "leftthigh": "left_knee",
            "rightknee": "right_knee", "kneer": "right_knee",
            "rightupperleg": "right_knee", "rightthigh": "right_knee",
            "leftfoot": "left_foot", "leftankle": "left_foot", "footl": "left_foot",
            "rightfoot": "right_foot", "rightankle": "right_foot", "footr": "right_foot",
            "leftelbow": "left_elbow", "elbowl": "left_elbow",
            "leftupperarm": "left_elbow",
            "rightelbow": "right_elbow", "elbowr": "right_elbow",
            "rightupperarm": "right_elbow",
        }
        return aliases.get(normalized)

    @staticmethod
    def _quaternion_multiply(
        left: tuple[float, float, float, float],
        right: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        lx, ly, lz, lw = left
        rx, ry, rz, rw = right
        return (
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
            lw * rw - lx * rx - ly * ry - lz * rz,
        )

    @staticmethod
    def _quaternion_inverse(
        quaternion: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        x, y, z, w = quaternion
        norm_sq = sum(component * component for component in quaternion)
        if norm_sq < 1e-12:
            return (0.0, 0.0, 0.0, 1.0)
        return (-x / norm_sq, -y / norm_sq, -z / norm_sq, w / norm_sq)

    def calibrate_orientation(self) -> int:
        """Capture current tracker orientations as neutral reference poses."""
        now = time.monotonic()
        with self._lock:
            self._orientation_reference = {
                name: tuple(pose["quaternion_xyzw"])
                for name, pose in self._trackers.items()
                if self.map_tracker_name(name) is not None
                and now - pose["received_at"] <= self.stale_after_s
            }
            return len(self._orientation_reference)

    def export_calibration(self) -> dict[str, list[float]]:
        """Return neutral references in a JSON-serializable representation."""
        with self._lock:
            return {
                name: list(quaternion)
                for name, quaternion in self._orientation_reference.items()
            }

    def load_calibration(self, data: dict[str, Any]) -> int:
        """Load validated neutral references from a saved Vectra settings file."""
        references: dict[str, tuple[float, float, float, float]] = {}
        for name, raw in data.items():
            if not isinstance(name, str) or self.map_tracker_name(name) is None:
                continue
            if not isinstance(raw, (list, tuple)) or len(raw) != 4:
                continue
            try:
                quaternion = tuple(float(value) for value in raw)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in quaternion):
                continue
            norm = math.sqrt(sum(value * value for value in quaternion))
            if norm < 1e-8:
                continue
            references[name] = tuple(value / norm for value in quaternion)
        with self._lock:
            self._orientation_reference = references
            return len(references)

    def reset_orientation(self) -> None:
        """Clear neutral references so incoming VMC poses are used unzeroed."""
        with self._lock:
            self._orientation_reference.clear()

    def fused_tracker_rotations(self) -> dict[str, list[float]]:
        """Return calibrated SlimeVR rotations keyed by Vectra FBT tracker names.

        Positions are deliberately not returned: the multi-camera solver remains
        authoritative for world-space position while VMC supplies orientation.
        """
        now = time.monotonic()
        with self._lock:
            trackers = deepcopy(self._trackers)
            references = dict(self._orientation_reference)
        output: dict[str, list[float]] = {}
        for source_name, pose in trackers.items():
            target_name = self.map_tracker_name(source_name)
            if target_name is None or now - pose["received_at"] > self.stale_after_s:
                continue
            current = tuple(pose["quaternion_xyzw"])
            reference = references.get(source_name)
            if reference is None:
                continue
            current = self._quaternion_multiply(
                current, self._quaternion_inverse(reference)
            )
            norm = math.sqrt(sum(component * component for component in current))
            if norm > 1e-8:
                current = tuple(component / norm for component in current)
            yaw, pitch, roll = self._quaternion_to_ypr(current)
            # Match SkeletonSolver/OSC tracker's [Z, X, Y] ordering.
            output[target_name] = [roll, pitch, yaw]
        return output

    @property
    def calibrated_tracker_count(self) -> int:
        with self._lock:
            return len(self._orientation_reference)

    def snapshot(self) -> dict[str, Any]:
        """Return an immutable-by-copy status snapshot for the GUI thread."""
        now = time.monotonic()
        with self._lock:
            age = None if self._last_packet_at is None else max(0.0, now - self._last_packet_at)
            recent = sum(stamp >= now - 1.0 for stamp in self._packet_times)
            return {
                "running": self.running,
                "connected": age is not None and age <= self.stale_after_s,
                "ever_received": self._last_packet_at is not None,
                "last_packet_age_s": age,
                "packet_rate_hz": float(recent),
                "packets_received": self._packets_received,
                "server_time_s": self._server_time_s,
                "skeleton_present": self._skeleton_present,
                "trackers": deepcopy(self._trackers),
                "bones": deepcopy(self._bones),
            }

    def close(self) -> None:
        """Stop the listener and release the UDP port."""
        with self._lock:
            server, thread = self._server, self._thread
            stop_event = self._stop_event
            self._server = None
            self._thread = None
            self._stop_event = None
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if server is not None:
            server.server_close()
