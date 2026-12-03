from pathlib import Path

import pytest

from vectra.cameras.network import (
    NetworkCameraProfile,
    NetworkCameraStore,
    validate_stream_url,
)


@pytest.mark.parametrize("scheme", ["rtsp", "rtsps", "http", "https"])
def test_supported_stream_schemes(scheme: str) -> None:
    url = f"{scheme}://camera.local:8554/live"
    assert validate_stream_url(url) == url


def test_rejects_webpage_without_supported_stream_scheme() -> None:
    with pytest.raises(ValueError):
        validate_stream_url("ftp://camera.local/live")


def test_profile_store_round_trip(tmp_path: Path) -> None:
    store = NetworkCameraStore(tmp_path / "network_cameras.json")
    profiles = [NetworkCameraProfile.create("Studio camera", "https://camera.local/live")]
    store.save(profiles)
    assert store.load() == profiles


def test_store_rejects_unknown_schema(tmp_path: Path) -> None:
    path = tmp_path / "network_cameras.json"
    path.write_text('{"schema_version": 99, "cameras": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        NetworkCameraStore(path).load()


def test_profile_requires_a_name() -> None:
    with pytest.raises(ValueError, match="name"):
        NetworkCameraProfile.create("  ", "https://camera.local/live")
