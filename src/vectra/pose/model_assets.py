"""Verified, cacheable downloads for optional pose-model assets."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen


OPENPOSE_BODY25_URL = (
    "http://vcl.snu.ac.kr/OpenPose/models/"
    "pose/body_25/pose_iter_584000.caffemodel"
)
OPENPOSE_BODY25_SHA256 = "44e3d7ebd8c8b62d4366d67127f1b562611a9e8fd0f4f3cdeeb4bb4a6ed12be6"
MEDIAPIPE_FULL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
MEDIAPIPE_FULL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
YOLO11N_POSE_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt"
)
YOLO11N_POSE_MD5 = "475cd7f66ff9f02e47cf6546bcab42a7"


def _digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_model(
    url: str,
    destination: str | Path,
    *,
    sha256: str | None = None,
    md5: str | None = None,
    min_bytes: int = 1024,
    timeout: int = 120,
) -> Path:
    """Download a model atomically and verify its size and optional digest."""
    target = Path(destination).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = sha256 or md5
    algorithm = "sha256" if sha256 else "md5"
    if target.is_file() and target.stat().st_size >= min_bytes:
        if expected is None or _digest(target, algorithm).lower() == expected.lower():
            return target
        target.unlink()

    temporary_name: str | None = None
    try:
        request = Request(url, headers={"User-Agent": "Vectra-Mocap/0.1 model-asset-manager"})
        with urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{target.name}.", suffix=".part",
                dir=target.parent, delete=False
            ) as output:
                temporary_name = output.name
                total = 0
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    total += len(chunk)
                output.flush()
                os.fsync(output.fileno())
        temporary = Path(temporary_name)
        if total < min_bytes:
            raise RuntimeError(
                f"Downloaded file is too small ({total} bytes); expected at least {min_bytes}."
            )
        if expected is not None:
            actual = _digest(temporary, algorithm).lower()
            if actual != expected.lower():
                raise RuntimeError(
                    f"Model checksum mismatch for {target.name}: expected {expected}, got {actual}."
                )
        os.replace(temporary, target)
        return target
    except (OSError, URLError, RuntimeError) as error:
        if temporary_name:
            Path(temporary_name).unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download model asset from {url} to {target}: {error}"
        ) from error


# Pinned Hugging Face mirror of the official BODY_25 weights. Its published
# SHA-256 is identical to the checksum used for the upstream OpenPose asset.
OPENPOSE_BODY25_MIRROR_URL = (
    "https://huggingface.co/camenduru/openpose/resolve/"
    "f4a22b0e6fa2a4a2b1e2d50bd589e8bb11ebea7c/"
    "models/pose/body_25/pose_iter_584000.caffemodel"
)


def ensure_openpose_body25(model_folder: str | Path) -> Path:
    destination = Path(model_folder) / "pose/body_25/pose_iter_584000.caffemodel"
    errors: list[str] = []
    # The mirror's actual BODY_25 file is 104,715,850 bytes, slightly below
    # 100 MiB. Keep a conservative floor, then rely on SHA-256 for integrity.
    # Retain upstream as a fallback because the historical SNU host can return 502.
    for url in (OPENPOSE_BODY25_MIRROR_URL, OPENPOSE_BODY25_URL):
        try:
            return download_model(
                url,
                destination,
                sha256=OPENPOSE_BODY25_SHA256,
                min_bytes=100_000_000,
            )
        except RuntimeError as error:
            errors.append(str(error))
    raise RuntimeError(
        "All BODY_25 model download sources failed. "
        + " | ".join(errors)
    )


def ensure_mediapipe_full(destination: str | Path) -> Path:
    return download_model(
        MEDIAPIPE_FULL_URL,
        destination,
        sha256=MEDIAPIPE_FULL_SHA256,
        min_bytes=8 * 1024 * 1024,
    )


RTMPOSE_M_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "rtmpose-m_simcc-coco_pt-aic-coco_420e-256x192-d8dd5ca4_20230127.pth"
)


def ensure_rtmpose_m(models_dir: str | Path) -> Path:
    return download_model(
        RTMPOSE_M_URL,
        Path(models_dir) / "rtmpose-m_coco-256x192.pth",
        min_bytes=20 * 1024 * 1024,
    )


def ensure_yolo11n_pose(destination: str | Path) -> Path:
    return download_model(
        YOLO11N_POSE_URL,
        destination,
        md5=YOLO11N_POSE_MD5,
        min_bytes=5 * 1024 * 1024,
    )
