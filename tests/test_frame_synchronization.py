from __future__ import annotations

from vectra.backend.synchronization import FramePacket, FrameSynchronizer


def packet(camera: str, timestamp_ms: int, sequence: int) -> FramePacket:
    return FramePacket(camera, (camera, sequence), timestamp_ms * 1_000_000, sequence)


def test_pairs_frames_by_capture_timestamp() -> None:
    sync = FrameSynchronizer(["front", "side"], max_skew_ms=40)
    sync.push(packet("front", 100, 1))
    sync.push(packet("front", 133, 2))
    sync.push(packet("side", 129, 1))

    result = sync.pop_synchronized(140_000_000)

    assert result is not None
    assert result["front"].sequence == 2
    assert result["side"].sequence == 1
    assert result["front"].timestamp_ns - result["side"].timestamp_ns == 4_000_000


def test_rejects_pair_outside_skew_window() -> None:
    sync = FrameSynchronizer(["front", "side"], max_skew_ms=25)
    sync.push(packet("front", 100, 1))
    sync.push(packet("side", 180, 1))

    assert sync.pop_synchronized(180_000_000) is None


def test_drops_stale_frames() -> None:
    sync = FrameSynchronizer(["front", "side"], max_age_ms=100)
    sync.push(packet("front", 100, 1))
    sync.push(packet("side", 100, 1))

    assert sync.pop_synchronized(250_000_000) is None
    assert sync.stats() == {"front": 0, "side": 0}


def test_does_not_accept_duplicate_or_out_of_order_sequences() -> None:
    sync = FrameSynchronizer(["front", "side"])
    sync.push(packet("front", 100, 2))
    sync.push(packet("front", 110, 1))

    assert sync.stats()["front"] == 1
