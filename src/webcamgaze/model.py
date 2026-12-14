"""Fetch and verify the MediaPipe Face Landmarker model (Apache-2.0).

The model is pinned by URL and SHA-256 so every run, and every replay, uses the
same weights. A changed model would break replay determinism (gate W2).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

from webcamgaze.paths import models_dir

MODEL_NAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MODEL_SIZE = 3_758_596


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(download: bool = True) -> Path:
    """Return a verified local copy of the model, downloading it once if needed.

    WEBCAMGAZE_MODEL points at an existing copy instead (it is still verified).
    """
    override = os.environ.get("WEBCAMGAZE_MODEL")
    path = Path(override) if override else models_dir() / MODEL_NAME
    if path.exists() and sha256_file(path) == MODEL_SHA256:
        return path
    if override or not download:
        raise FileNotFoundError(f"No verified {MODEL_NAME} at {path}")
    tmp = path.with_suffix(".part")
    print(f"Downloading {MODEL_NAME} ({MODEL_SIZE / 1e6:.1f} MB) ...")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    got = sha256_file(tmp)
    if got != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{MODEL_NAME} checksum mismatch: got {got}")
    os.replace(tmp, path)
    return path
