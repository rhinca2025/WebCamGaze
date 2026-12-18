"""Per-frame features taken from Face Landmarker output.

Eye naming follows the subject: "r" is the person's right eye, which appears on
the left of an unmirrored webcam image. Landmark indices are from MediaPipe's
478-point face mesh with iris refinement (468-477).

Phase 0 only records these features. Phase 1 turns them into screen gaze with a
per-user calibration, so nothing here claims to be a gaze direction.

The eye-mesh block (eye_mesh, MESH_INDICES) follows the feature extraction of
EyeTrax 0.4.0 by ck-zhang (MIT License, Copyright (c) 2024 ck-zhang,
https://github.com/ck-zhang/eyetrax). The landmark index lists are copied from
its constants.py; the rest is written here. See THIRD_PARTY_NOTICES.md.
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


# Upper and lower eyelid midpoints per eye, used for the vertical cue.
LID_R = (159, 145)
LID_L = (386, 374)

# Calibration inputs, in this order. Eye features are unitless (eye widths or
# ratios), head angles are degrees and head position is the translation of
# MediaPipe's face transform (centimetres in its canonical face space).
GAZE_FEATURES = (
    "u_r", "v_r", "lid_r", "ear_r",
    "u_l", "v_l", "lid_l", "ear_l",
    "yaw", "pitch", "roll",
    "tx", "ty", "tz",
)  # fmt: skip


def lid_position(px: np.ndarray, eye: tuple[int, ...], lids: tuple[int, int], iris: int) -> float:
    """Iris height between the eyelids: 0 at the upper lid midpoint, 1 at the lower.

    Measured along the eye's own vertical axis (perpendicular to the corner line),
    so head roll does not leak into it. When the eye looks down, the upper lid
    follows the iris and the lids close, so this complements the iris v offset,
    which alone is the weakest webcam cue.
    """
    outer, inner = px[eye[0]], px[eye[1]]
    axis = outer - inner
    n = np.array([-axis[1], axis[0]], dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if norm <= 0.0:
        return 0.5
    n /= norm
    if n[1] < 0:
        n = -n  # point "down" in the image
    top = float(px[lids[0]] @ n)
    bottom = float(px[lids[1]] @ n)
    span = bottom - top
    if abs(span) < 1e-6:
        return 0.5
    return (float(px[iris] @ n) - top) / span


# Landmarks around each eye (brows, lids, iris ring, socket) and a few on the
# rest of the face, from EyeTrax 0.4.0 constants.py (MIT, Copyright (c) 2024
# ck-zhang). "LEFT" there is the left of the image, the person's right eye.
# fmt: off
_MESH_LEFT = (
    107, 66, 105, 63, 70, 55, 65, 52, 53, 46,
    468, 469, 470, 471, 472, 133, 33,
    173, 157, 158, 159, 160, 161, 246,
    155, 154, 153, 145, 144, 163, 7,
    243, 190, 56, 28, 27, 29, 30, 247,
    130, 25, 110, 24, 23, 22, 26, 112,
    244, 189, 221, 222, 223, 224, 225, 113,
    226, 31, 228, 229, 230, 231, 232, 233,
    193, 245, 128, 121, 120, 119, 118, 117,
    111, 35, 124, 143, 156,
)
_MESH_RIGHT = (
    336, 296, 334, 293, 300, 285, 295, 282, 283, 276,
    473, 476, 475, 474, 477, 362, 263,
    398, 384, 385, 386, 387, 388, 466,
    382, 381, 380, 374, 373, 390, 249,
    463, 414, 286, 258, 257, 259, 260, 467,
    359, 255, 339, 254, 253, 252, 256, 341,
    464, 413, 441, 442, 443, 444, 445, 342,
    446, 261, 448, 449, 450, 451, 452, 453,
    417, 465, 357, 350, 349, 348, 347, 346,
    340, 265, 353, 372, 383,
)
_MESH_MUTUAL = (4, 10, 151, 9, 152, 234, 454, 58, 288)  # nose, top, forehead, brow, chin, sides, jaw
# fmt: on
MESH_INDICES = _MESH_LEFT + _MESH_RIGHT + _MESH_MUTUAL
MESH_DIM = 3 * len(MESH_INDICES) + 3  # (x, y, z) per point, then three head angles
FEATURE_DIM = len(GAZE_FEATURES) + MESH_DIM


def eye_mesh(landmarks: np.ndarray) -> np.ndarray:
    """EyeTrax-style eye features: MESH_INDICES points in a head frame, plus its angles.

    The frame's origin is the midpoint of the outer eye corners (33, 263), x runs
    from one corner to the other, y points toward the top of the head (10), and
    points are scaled by the corner distance. So the iris moving inside the eye
    shows up directly, with head position and size taken out. Works on the
    normalized landmarks, as EyeTrax does.
    """
    p = np.asarray(landmarks, dtype=np.float64)[:, :3]
    a, b, top = p[33], p[263], p[10]
    centre = (a + b) / 2.0
    x = b - a
    x /= np.linalg.norm(x) + 1e-9
    y = top - centre
    y /= np.linalg.norm(y) + 1e-9
    y = y - (y @ x) * x
    y /= np.linalg.norm(y) + 1e-9
    z = np.cross(x, y)
    z /= np.linalg.norm(z) + 1e-9
    r = np.column_stack((x, y, z))
    q = (p[list(MESH_INDICES)] - centre) @ r
    span = float(np.linalg.norm(r.T @ (b - a)))
    if span > 1e-7:
        q /= span
    yaw = math.atan2(r[1, 0], r[0, 0])
    pitch = math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2]))
    roll = math.atan2(r[2, 1], r[2, 2])
    return np.concatenate([q.ravel(), [yaw, pitch, roll]])


def gaze_features(landmarks: np.ndarray, matrix: np.ndarray | None, width: int, height: int) -> np.ndarray:
    """One float64 vector of FEATURE_DIM per frame: GAZE_FEATURES, then eye_mesh."""
    px = to_pixels(landmarks, width, height)
    ur, vr = iris_in_eye(px, EYE_R, IRIS_R)
    ul, vl = iris_in_eye(px, EYE_L, IRIS_L)
    if matrix is not None:
        m = np.asarray(matrix, dtype=np.float64)
        yaw, pitch, roll = head_pose_deg(m)
        tx, ty, tz = (float(v) for v in m[:3, 3])
    else:
        yaw = pitch = roll = tx = ty = tz = 0.0
    return np.array(
        [
            ur, vr, lid_position(px, EYE_R, LID_R, IRIS_R), eye_aspect_ratio(px, EYE_R),
            ul, vl, lid_position(px, EYE_L, LID_L, IRIS_L), eye_aspect_ratio(px, EYE_L),
            yaw, pitch, roll,
            tx, ty, tz,
            *eye_mesh(landmarks),
        ],
        dtype=np.float64,
    )  # fmt: skip
