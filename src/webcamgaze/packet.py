"""The gaze packet and its canonical encoding.

The packet keeps the October design's shape {t, x, y, conf, head, ear} so later
phases can publish it over a localhost socket unchanged. In Phase 0 there is no
calibration yet, so x and y are always None and the Phase 0 extras (frame index,
iris positions) ride along.

Canonical encoding (sorted keys, no spaces, Python's round-trip float repr) makes
two identical packets byte-identical, which is what gate W2 compares.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from webcamgaze import features as F


@dataclass(frozen=True)
class GazePacket:
    idx: int  # frame index within the session
    t: int  # capture time in ms since session start (also MediaPipe's timestamp)
    x: float | None = None  # screen px, from Phase 1 on
    y: float | None = None
    conf: float = 0.0  # 1.0 when a face is tracked, 0.0 otherwise (Phase 0)
    head: dict[str, float] | None = None  # yaw, pitch, roll in degrees
    ear: dict[str, float] | None = None  # eye aspect ratio per eye: l, r
    iris_px: dict[str, list[float]] | None = None  # iris centre in frame px: l, r
    iris_eye: dict[str, list[float]] | None = None  # iris (u, v) in eye frame: l, r
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "idx": self.idx,
            "t": self.t,
            "x": self.x,
            "y": self.y,
            "conf": self.conf,
            "head": self.head,
            "ear": self.ear,
            "iris_px": self.iris_px,
            "iris_eye": self.iris_eye,
        }
        if self.extra:
            d["extra"] = self.extra
        return d

    def encode(self) -> str:
        return canonical_json(self.to_dict())

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "GazePacket":
        return GazePacket(
            idx=d["idx"],
            t=d["t"],
            x=d.get("x"),
            y=d.get("y"),
            conf=d.get("conf", 0.0),
            head=d.get("head"),
            ear=d.get("ear"),
            iris_px=d.get("iris_px"),
            iris_eye=d.get("iris_eye"),
            extra=d.get("extra", {}),
        )


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def make_packet(
    idx: int,
    t_ms: int,
    landmarks: np.ndarray | None,
    matrix: np.ndarray | None,
    width: int,
    height: int,
) -> GazePacket:
    if landmarks is None:
        return GazePacket(idx=idx, t=t_ms)
    px = F.to_pixels(landmarks, width, height)
    head = None
    if matrix is not None:
        yaw, pitch, roll = F.head_pose_deg(matrix)
        head = {"yaw": yaw, "pitch": pitch, "roll": roll}
    return GazePacket(
        idx=idx,
        t=t_ms,
        conf=1.0,
        head=head,
        ear={"l": F.eye_aspect_ratio(px, F.EYE_L), "r": F.eye_aspect_ratio(px, F.EYE_R)},
        iris_px={"l": px[F.IRIS_L].tolist(), "r": px[F.IRIS_R].tolist()},
        iris_eye={
            "l": list(F.iris_in_eye(px, F.EYE_L, F.IRIS_L)),
            "r": list(F.iris_in_eye(px, F.EYE_R, F.IRIS_R)),
        },
    )


class StreamDigest:
    """Running SHA-256 over a sequence of encoded packets."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()
        self.count = 0

    def add(self, line: str) -> None:
        self._h.update(line.encode("utf-8"))
        self._h.update(b"\n")
        self.count += 1

    def hexdigest(self) -> str:
        return self._h.hexdigest()
