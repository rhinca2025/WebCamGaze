"""Per-frame features taken from Face Landmarker output.

Eye naming follows the subject: "r" is the person's right eye, which appears on
the left of an unmirrored webcam image. Landmark indices are from MediaPipe's
478-point face mesh with iris refinement (468-477).

Phase 0 only records these features. Phase 1 turns them into screen gaze with a
per-user calibration, so nothing here claims to be a gaze direction.
"""

from __future__ import annotations

import math

import numpy as np

# (outer corner, inner corner, upper-1, upper-2, lower-2, lower-1) per eye,
# arranged so EAR = (|u1-l1| + |u2-l2|) / (2 |outer-inner|).
EYE_R = (33, 133, 160, 158, 153, 144)
EYE_L = (263, 362, 385, 387, 373, 380)
IRIS_R = 468  # centre of the iris ring 468-472
IRIS_L = 473  # centre of the iris ring 473-477
NUM_LANDMARKS = 478


def to_pixels(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Normalized (x, y, z) landmarks to float64 pixel (x, y)."""
    xy = landmarks[:, :2].astype(np.float64)
    return xy * np.array([width, height], dtype=np.float64)


def eye_aspect_ratio(px: np.ndarray, eye: tuple[int, ...]) -> float:
    outer, inner, u1, u2, l2, l1 = (px[i] for i in eye)
    width = float(np.linalg.norm(outer - inner))
    if width <= 0.0:
        return 0.0
    return float((np.linalg.norm(u1 - l1) + np.linalg.norm(u2 - l2)) / (2.0 * width))


def iris_in_eye(px: np.ndarray, eye: tuple[int, ...], iris: int) -> tuple[float, float]:
    """Iris centre in the eye's own frame.

    u runs from the inner corner (0) to the outer corner (1); v is the offset
    perpendicular to that line, in eye widths, positive toward the lower lid side
    of the image. Both are unitless and so independent of camera resolution.
    """
    outer, inner = px[eye[0]], px[eye[1]]
    axis = outer - inner
    length2 = float(axis @ axis)
    if length2 <= 0.0:
        return (0.0, 0.0)
    d = px[iris] - inner
    u = float(d @ axis) / length2
    normal = np.array([-axis[1], axis[0]])
    v = float(d @ normal) / length2
    # Orient v so that "down in the image" is positive for both eyes.
    if normal[1] < 0:
        v = -v
    return (u, v)


def head_pose_deg(matrix: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch, roll in degrees from a 4x4 face transformation matrix.

    Uses R = Ry(yaw) @ Rx(pitch) @ Rz(roll) on the row-normalized rotation part.
    The signs are a convention for logging; Phase 1 calibration does not depend
    on them.
    """
    r = np.asarray(matrix, dtype=np.float64)[:3, :3]
    norms = np.linalg.norm(r, axis=0)
    norms[norms == 0] = 1.0
    r = r / norms
    pitch = math.asin(max(-1.0, min(1.0, -r[1, 2])))
    yaw = math.atan2(r[0, 2], r[2, 2])
    roll = math.atan2(r[1, 0], r[1, 1])
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def rotation_from_euler_deg(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Inverse of head_pose_deg, used by the tests."""
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = ry @ rx @ rz
    return m
