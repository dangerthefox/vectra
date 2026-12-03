"""Timestamp-aware multi-camera frame pairing with explicit drop diagnostics."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import statistics
from typing import Any


@dataclass(frozen=True, slots=True)
class FramePacket:
    camera_id: str
    frame: Any
    timestamp_ns: int
    sequence: int


class FrameSynchronizer:
    """Keep bounded per-camera queues and emit closest complete frame sets."""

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
        self.max_queue = int(max_queue)
        self._queues = {camera_id: deque() for camera_id in ids}
        self._last_sequence = {camera_id: -1 for camera_id in ids}
        self._dropped_overflow = {camera_id: 0 for camera_id in ids}
        self._dropped_stale = {camera_id: 0 for camera_id in ids}
        self._ignored_out_of_order = {camera_id: 0 for camera_id in ids}
        self._dropped_skew = 0
        self._paired_sets = 0
        self._last_arrival_ns = {camera_id: None for camera_id in ids}
        self._arrival_intervals_ms = {camera_id: deque(maxlen=60) for camera_id in ids}

    def push(self, packet: FramePacket) -> None:
        if packet.camera_id not in self._queues:
            raise KeyError(f"Unexpected camera {packet.camera_id!r}.")
        if packet.timestamp_ns < 0 or packet.sequence < 0:
            raise ValueError("Frame timestamp and sequence must be non-negative.")
        if packet.sequence <= self._last_sequence[packet.camera_id]:
            self._ignored_out_of_order[packet.camera_id] += 1
            return
        self._last_sequence[packet.camera_id] = packet.sequence
        previous = self._last_arrival_ns[packet.camera_id]
        if previous is not None and packet.timestamp_ns > previous:
            self._arrival_intervals_ms[packet.camera_id].append((packet.timestamp_ns - previous) / 1_000_000)
        self._last_arrival_ns[packet.camera_id] = packet.timestamp_ns
        queue = self._queues[packet.camera_id]
        if len(queue) >= self.max_queue:
            queue.popleft()
            self._dropped_overflow[packet.camera_id] += 1
        queue.append(packet)

    def pop_synchronized(self, now_ns: int) -> dict[str, FramePacket] | None:
        """Return a complete, low-skew set, dropping stale packets as needed."""
        for camera_id, queue in self._queues.items():
            while queue and now_ns - queue[0].timestamp_ns > self.max_age_ns:
                queue.popleft()
                self._dropped_stale[camera_id] += 1
        if any(not queue for queue in self._queues.values()):
            return None

        # Anchor on the newest packet from the latest stream, then select the
        # nearest timestamp in every other queue. No packet is reused.
        anchor = max(queue[-1].timestamp_ns for queue in self._queues.values())
        chosen: dict[str, FramePacket] = {}
        for camera_id, queue in self._queues.items():
            chosen[camera_id] = min(
                queue, key=lambda item: abs(item.timestamp_ns - anchor)
            )
        timestamps = [packet.timestamp_ns for packet in chosen.values()]
        if max(timestamps) - min(timestamps) > self.max_skew_ns:
            oldest = min(timestamps)
            for queue in self._queues.values():
                while queue and queue[0].timestamp_ns <= oldest:
                    queue.popleft()
                    self._dropped_skew += 1
            return None

        for camera_id, packet in chosen.items():
            queue = self._queues[camera_id]
            while queue:
                current = queue.popleft()
                if current.sequence == packet.sequence:
                    break
        self._paired_sets += 1
        return chosen

    def stats(self) -> dict[str, int]:
        """Current queued frame counts, retained for existing callers."""
        return {camera_id: len(queue) for camera_id, queue in self._queues.items()}

    def diagnostics(self, now_ns: int | None = None) -> dict:
        """Arrival-time and queue-age metrics; timestamps are not sensor capture times."""
        arrival = {}
        for camera_id, intervals in self._arrival_intervals_ms.items():
            values = list(intervals)
            arrival[camera_id] = {
                "interval_median_ms": round(statistics.median(values), 2) if values else None,
                "interval_mean_ms": round(statistics.fmean(values), 2) if values else None,
                "interval_jitter_ms": round(statistics.pstdev(values), 2) if len(values) > 1 else None,
                "interval_max_ms": round(max(values), 2) if values else None,
                "samples": len(values),
            }
        queue_age = {}
        if now_ns is not None:
            queue_age = {
                camera_id: round(max(0, now_ns - queue[-1].timestamp_ns) / 1_000_000, 2) if queue else None
                for camera_id, queue in self._queues.items()
            }
        """Cumulative frame-pairing counters suitable for the live debug monitor."""
        return {
            "timestamp_semantics": "pc_frame_read_return_not_sensor_capture_time",
            "arrival_intervals": arrival,
            "newest_queued_frame_age_ms": queue_age,
            "queued": self.stats(),
            "dropped_overflow": dict(self._dropped_overflow),
            "dropped_stale": dict(self._dropped_stale),
            "ignored_out_of_order": dict(self._ignored_out_of_order),
            "dropped_skew": self._dropped_skew,
            "paired_sets": self._paired_sets,
            "max_skew_ms": self.max_skew_ns / 1_000_000,
            "max_age_ms": self.max_age_ns / 1_000_000,
        }
