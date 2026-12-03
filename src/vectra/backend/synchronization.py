"""Timestamp-aware multi-camera frame pairing.

Frames are paired by capture time rather than arrival order. The synchronizer is
independent of Qt and can be tested with deterministic timestamps.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FramePacket:
    camera_id: str
    frame: Any
    timestamp_ns: int
    sequence: int


class FrameSynchronizer:
    """Keep bounded per-camera queues and emit the closest complete frame set."""

    def __init__(
        self,
        camera_ids: tuple[str, ...] | list[str],
        *,
        max_skew_ms: float = 80.0,
        max_queue: int = 8,
        max_age_ms: float = 500.0,
    ) -> None:
        ids = tuple(dict.fromkeys(camera_ids))
        if len(ids) < 2:
            raise ValueError("Frame synchronization requires at least two cameras.")
        if max_skew_ms <= 0 or max_queue < 2 or max_age_ms <= 0:
            raise ValueError("Synchronization limits must be positive.")
        self.camera_ids = ids
        self.max_skew_ns = int(max_skew_ms * 1_000_000)
        self.max_age_ns = int(max_age_ms * 1_000_000)
        self._queues = {camera_id: deque(maxlen=max_queue) for camera_id in ids}
        self._last_sequence = {camera_id: -1 for camera_id in ids}

    def push(self, packet: FramePacket) -> None:
        if packet.camera_id not in self._queues:
            raise KeyError(f"Unexpected camera {packet.camera_id!r}.")
        if packet.timestamp_ns < 0 or packet.sequence < 0:
            raise ValueError("Frame timestamp and sequence must be non-negative.")
        if packet.sequence <= self._last_sequence[packet.camera_id]:
            return
        self._last_sequence[packet.camera_id] = packet.sequence
        self._queues[packet.camera_id].append(packet)

    def pop_synchronized(self, now_ns: int) -> dict[str, FramePacket] | None:
        """Return a complete, low-skew set, dropping stale packets as needed."""
        for queue in self._queues.values():
            while queue and now_ns - queue[0].timestamp_ns > self.max_age_ns:
                queue.popleft()
        if any(not queue for queue in self._queues.values()):
            return None

        # Anchor on the newest packet from the slowest/latest stream, then choose
        # the nearest packet from every other camera.
        anchor = max(queue[-1].timestamp_ns for queue in self._queues.values())
        chosen: dict[str, FramePacket] = {}
        for camera_id, queue in self._queues.items():
            packet = min(queue, key=lambda item: abs(item.timestamp_ns - anchor))
            chosen[camera_id] = packet
        timestamps = [packet.timestamp_ns for packet in chosen.values()]
        if max(timestamps) - min(timestamps) > self.max_skew_ns:
            # Discard packets that cannot participate in a future match.
            oldest = min(timestamps)
            for queue in self._queues.values():
                while queue and queue[0].timestamp_ns <= oldest:
                    queue.popleft()
            return None

        # Consume through the selected packet so old frames cannot be reused.
        for camera_id, packet in chosen.items():
            queue = self._queues[camera_id]
            while queue:
                current = queue.popleft()
                if current.sequence == packet.sequence:
                    break
        return chosen

    def stats(self) -> dict[str, int]:
        return {camera_id: len(queue) for camera_id, queue in self._queues.items()}
