"""MediaPipe Face Landmarker wrapper.

Runs in VIDEO mode: synchronous, one call per frame, with the caller's
timestamp. Unlike LIVE_STREAM mode this has no internal frame dropping or
callback threads, so the same frames with the same timestamps give the same
output. That is the property gate W2 relies on. MediaPipe's Python package runs
on CPU on Windows, which is what gate W1 measures.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # keep MediaPipe's start-up logging quiet

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import numpy as np  # noqa: E402
from mediapipe.tasks.python import BaseOptions, vision  # noqa: E402

from webcamgaze.features import NUM_LANDMARKS  # noqa: E402
from webcamgaze.model import model_path  # noqa: E402

# One raw record per frame: [face flag, 478 x (x, y, z), 4x4 matrix], float32.
RAW_FLOATS = 1 + NUM_LANDMARKS * 3 + 16
RAW_BYTES = RAW_FLOATS * 4


@dataclass
class FaceResult:
    landmarks: np.ndarray | None  # (478, 3) float32, normalized image coords
    matrix: np.ndarray | None  # (4, 4) float32 face transformation

    def raw_record(self) -> bytes:
        rec = np.zeros(RAW_FLOATS, dtype=np.float32)
        if self.landmarks is not None:
            rec[0] = 1.0
            rec[1 : 1 + NUM_LANDMARKS * 3] = self.landmarks.reshape(-1)
            if self.matrix is not None:
                rec[1 + NUM_LANDMARKS * 3 :] = self.matrix.reshape(-1)
        return rec.tobytes()


class FaceTracker:
    def __init__(
        self,
        model: Path | None = None,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model or model_path())),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(options)
        self._last_t = -1

    def process(self, bgr: np.ndarray, t_ms: int) -> FaceResult:
        if t_ms <= self._last_t:
            raise ValueError(f"timestamps must increase: {t_ms} after {self._last_t}")
        self._last_t = t_ms
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        r = self._lm.detect_for_video(image, t_ms)
        if not r.face_landmarks:
            return FaceResult(None, None)
        pts = r.face_landmarks[0]
        lm = np.array([(p.x, p.y, p.z) for p in pts], dtype=np.float32)
        mat = None
        if r.facial_transformation_matrixes:
            mat = np.asarray(r.facial_transformation_matrixes[0], dtype=np.float32).reshape(4, 4)
        return FaceResult(lm, mat)

    def close(self) -> None:
        self._lm.close()

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
