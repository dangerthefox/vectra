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
