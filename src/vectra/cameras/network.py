"""Persistent network-camera profiles and URL validation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

SUPPORTED_SCHEMES = {"rtsp", "rtsps", "http", "https"}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def normalize_sha256_fingerprint(value: str | None) -> str | None:
    """Normalize a SHA-256 certificate fingerprint to 64 lowercase hex digits."""
    if value is None or not value.strip():
        return None
    normalized = value.strip().lower().replace(":", "").replace("-", "").replace(" ", "")
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError("Certificate SHA-256 must contain exactly 64 hexadecimal characters.")
    return normalized


def validate_stream_url(url: str) -> str:
    """Normalize and validate a direct camera-stream URL (not a web page)."""
    normalized = url.strip()
    parsed = urlparse(normalized)
    if parsed.scheme.lower() not in SUPPORTED_SCHEMES or not parsed.hostname:
        raise ValueError("Use a complete RTSP(S), HTTP, or HTTPS camera stream URL.")
    if parsed.username is not None and parsed.password is None:
        raise ValueError("A username was supplied without a password.")
    return normalized


@dataclass(frozen=True, slots=True)
class NetworkCameraProfile:
    """A named network camera stream saved between application sessions."""

    id: str
    name: str
    url: str
    sha256_fingerprint: str | None = None

    @classmethod
    def create(
        cls, name: str, url: str, sha256_fingerprint: str | None = None
    ) -> "NetworkCameraProfile":
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Camera name cannot be empty.")
        clean_url = validate_stream_url(url)
        fingerprint = normalize_sha256_fingerprint(sha256_fingerprint)
        if urlparse(clean_url).scheme.lower() == "https" and fingerprint is None:
            raise ValueError("Enter the HTTPS camera certificate SHA-256 fingerprint.")
        return cls(
            id=uuid4().hex,
            name=clean_name,
            url=clean_url,
            sha256_fingerprint=fingerprint,
        )


class NetworkCameraStore:
    """Atomically persist network camera profiles as a small JSON document."""

    SCHEMA_VERSION = 2

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> list[NetworkCameraProfile]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Network-camera profile file must contain a JSON object.")
            version = payload.get("schema_version")
            if version not in (1, self.SCHEMA_VERSION):
                raise ValueError("Unsupported network-camera profile schema.")
            cameras = payload.get("cameras", [])
            if not isinstance(cameras, list):
                raise ValueError("Network-camera profiles must be stored in a list.")
            profiles = [
                NetworkCameraProfile(
                    id=str(item["id"]),
                    name=str(item["name"]),
                    url=validate_stream_url(str(item["url"])),
                    sha256_fingerprint=normalize_sha256_fingerprint(
                        item.get("sha256_fingerprint")
                    ),
                )
                for item in cameras
            ]
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"Could not read network-camera profiles: {error}") from error
        return profiles

    def save(self, profiles: list[NetworkCameraProfile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "cameras": [asdict(profile) for profile in profiles],
        }
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, self.path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


def certificate_sha256_from_der(certificate_der: bytes) -> str:
    """Return the lowercase SHA-256 fingerprint of a DER-encoded certificate."""
    return hashlib.sha256(certificate_der).hexdigest()
