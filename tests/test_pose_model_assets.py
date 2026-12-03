"""Tests for safe, atomic pose-model downloads."""
from __future__ import annotations

import hashlib

import pytest

from vectra.pose import model_assets


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _size: int = -1):
        if not self.payload:
            return b""
        chunk, self.payload = self.payload, b""
        return chunk


def test_download_model_writes_and_verifies_checksum(tmp_path, monkeypatch):
    payload = b"vectra-test-model" * 100
    monkeypatch.setattr(model_assets, "urlopen", lambda *_a, **_k: FakeResponse(payload))
    target = tmp_path / "models" / "pose.bin"
    result = model_assets.download_model(
        "https://models.example/pose.bin",
        target,
        sha256=hashlib.sha256(payload).hexdigest(),
        min_bytes=100,
    )
    assert result == target
    assert target.read_bytes() == payload
    assert not list(target.parent.glob("*.part"))


def test_download_model_rejects_checksum_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(model_assets, "urlopen", lambda *_a, **_k: FakeResponse(b"x" * 2048))
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        model_assets.download_model(
            "https://models.example/pose.bin",
            tmp_path / "pose.bin",
            sha256="0" * 64,
            min_bytes=100,
        )
    assert not (tmp_path / "pose.bin").exists()


def test_download_model_reuses_verified_existing_file(tmp_path, monkeypatch):
    payload = b"already downloaded model" * 100
    target = tmp_path / "pose.bin"
    target.write_bytes(payload)

    def unexpected_download(*_args, **_kwargs):
        raise AssertionError("existing valid model should not be downloaded again")

    monkeypatch.setattr(model_assets, "urlopen", unexpected_download)
    result = model_assets.download_model(
        "https://models.example/pose.bin",
        target,
        sha256=hashlib.sha256(payload).hexdigest(),
        min_bytes=100,
    )
    assert result == target



def test_openpose_uses_verified_mirror_before_upstream_fallback(tmp_path, monkeypatch):
    attempted = []

    def fake_download(url, destination, **kwargs):
        attempted.append(url)
        assert kwargs["sha256"] == model_assets.OPENPOSE_BODY25_SHA256
        assert kwargs["min_bytes"] == 100 * 1024 * 1024
        if len(attempted) == 1:
            raise RuntimeError("HTTP Error 502: Bad Gateway")
        return destination

    monkeypatch.setattr(model_assets, "download_model", fake_download)
    result = model_assets.ensure_openpose_body25(tmp_path / "openpose-models")

    assert attempted == [
        model_assets.OPENPOSE_BODY25_MIRROR_URL,
        model_assets.OPENPOSE_BODY25_URL,
    ]
    assert result == (
        tmp_path / "openpose-models" / "pose" / "body_25" / "pose_iter_584000.caffemodel"
    )


def test_openpose_reports_both_failed_download_sources(tmp_path, monkeypatch):
    def fail_download(url, _destination, **_kwargs):
        raise RuntimeError(f"failed: {url}")

    monkeypatch.setattr(model_assets, "download_model", fail_download)
    with pytest.raises(RuntimeError, match="All BODY_25 model download sources failed") as error:
        model_assets.ensure_openpose_body25(tmp_path / "openpose-models")

    assert model_assets.OPENPOSE_BODY25_MIRROR_URL in str(error.value)
    assert model_assets.OPENPOSE_BODY25_URL in str(error.value)
