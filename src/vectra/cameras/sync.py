"""Timestamp-based coordination primitives for multi-camera capture."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from time import monotonic_ns


@dataclass(frozen=True, slots=True)
class SyncSnapshot:
    camera_count: int
    skew_ms: float | None
    newest_age_ms: float | None


class MultiCameraSynchronizer:
    """Track latest monotonic capture timestamps and report inter-camera skew.

    Frames remain independently available to consumers; this class measures
    timing quality without pretending that unsynchronized USB/RTSP clocks align.
    """

    def __init__(self, stale_after_ms: float = 1000.0) -> None:
        self.stale_after_ns = int(stale_after_ms * 1_000_000)
        self._timestamps: dict[str, int] = {}
        self._lock = Lock()

    def update(self, camera_id: str, timestamp_ns: int) -> SyncSnapshot:
        with self._lock:
            self._timestamps[camera_id] = timestamp_ns
            return self._snapshot_locked(timestamp_ns)

    def remove(self, camera_id: str) -> None:
        with self._lock:
            self._timestamps.pop(camera_id, None)

    def snapshot(self) -> SyncSnapshot:
        with self._lock:
            return self._snapshot_locked(monotonic_ns())

    def _snapshot_locked(self, now_ns: int) -> SyncSnapshot:
        fresh = [
            stamp for stamp in self._timestamps.values()
            if now_ns - stamp <= self.stale_after_ns
        ]
        if not fresh:
            return SyncSnapshot(0, None, None)
        skew = (max(fresh) - min(fresh)) / 1_000_000
        age = max(0, now_ns - max(fresh)) / 1_000_000
        return SyncSnapshot(len(fresh), skew if len(fresh) > 1 else None, age)
