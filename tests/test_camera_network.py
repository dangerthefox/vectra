from pathlib import Path

import pytest

from vectra.cameras.network import (
    NetworkCameraProfile,
    NetworkCameraStore,
    discover_https_certificate_sha256,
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

 
@pytest.mark.parametrize(
    "fingerprint",
    [
        "a" * 64,
        ":".join(["aa"] * 32),
        "AA-" * 31 + "AA",
    ],
)
def test_https_profile_accepts_and_normalizes_sha256(fingerprint: str) -> None:
    profile = NetworkCameraProfile.create(
        "Secure camera", "https://camera.local/mjpeg", fingerprint
    )
    assert profile.sha256_fingerprint == "aa" * 32


def test_https_profile_can_be_created_before_pin_is_discovered() -> None:
    profile = NetworkCameraProfile.create("Secure camera", "https://camera.local/mjpeg")
    assert profile.sha256_fingerprint is None


def test_rejects_invalid_sha256_fingerprint() -> None:
    with pytest.raises(ValueError, match="64 hexadecimal"):
        NetworkCameraProfile.create(
            "Secure camera", "https://camera.local/mjpeg", "not-a-fingerprint"
        )


def test_schema_one_profiles_still_load_without_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "network_cameras.json"
    path.write_text(
        '{"schema_version": 1, "cameras": [{"id": "old", "name": "Old camera", '
        '"url": "https://camera.local/mjpeg"}]}',
        encoding="utf-8",
    )
    profile = NetworkCameraStore(path).load()[0]
    assert profile.sha256_fingerprint is None



def test_certificate_discovery_requires_https() -> None:
    with pytest.raises(ValueError, match="HTTPS"):
        discover_https_certificate_sha256("http://camera.local/mjpeg")
