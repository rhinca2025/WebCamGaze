import numpy as np
import pytest

from webcamgaze import features as F


@pytest.mark.parametrize("ypr", [(0, 0, 0), (20, -10, 5), (-35, 15, -12), (60, 30, 25)])
def test_head_pose_round_trip(ypr):
    m = F.rotation_from_euler_deg(*ypr)
    assert np.allclose(F.head_pose_deg(m), ypr, atol=1e-9)


def test_head_pose_ignores_uniform_scale():
    m = F.rotation_from_euler_deg(10, 5, -3)
    m[:3, :3] *= 2.5
    assert np.allclose(F.head_pose_deg(m), (10, 5, -3), atol=1e-9)


def _eye_points(open_ratio):
    px = np.zeros((F.NUM_LANDMARKS, 2))
    outer, inner, u1, u2, l2, l1 = F.EYE_R
    px[outer] = (0, 0)
    px[inner] = (30, 0)
    h = open_ratio * 30
    px[u1], px[l1] = (10, -h / 2), (10, h / 2)
    px[u2], px[l2] = (20, -h / 2), (20, h / 2)
    px[F.IRIS_R] = (15, 0)
    return px


def test_eye_aspect_ratio():
    assert F.eye_aspect_ratio(_eye_points(0.3), F.EYE_R) == pytest.approx(0.3)
    assert F.eye_aspect_ratio(_eye_points(0.0), F.EYE_R) == pytest.approx(0.0)


def test_iris_in_eye_centre():
    u, v = F.iris_in_eye(_eye_points(0.3), F.EYE_R, F.IRIS_R)
    assert u == pytest.approx(0.5)
    assert v == pytest.approx(0.0)


def test_iris_in_eye_down_is_positive():
    px = _eye_points(0.3)
    px[F.IRIS_R] = (15, 3)
    assert F.iris_in_eye(px, F.EYE_R, F.IRIS_R)[1] > 0


def test_degenerate_eye_is_safe():
    px = np.zeros((F.NUM_LANDMARKS, 2))
    assert F.eye_aspect_ratio(px, F.EYE_L) == 0.0
    assert F.iris_in_eye(px, F.EYE_L, F.IRIS_L) == (0.0, 0.0)


def _face(rng):
    lm = rng.uniform(0.3, 0.7, size=(F.NUM_LANDMARKS, 3))
    lm[:, 2] = rng.normal(0, 0.02, F.NUM_LANDMARKS)
    lm[33], lm[263], lm[10] = (0.40, 0.45, 0.0), (0.60, 0.45, 0.0), (0.50, 0.25, -0.01)
    return lm


def test_eye_mesh_ignores_head_position_size_and_roll():
    rng = np.random.default_rng(3)
    lm = _face(rng)
    base = F.eye_mesh(lm)
    assert base.shape == (F.MESH_DIM,) == (3 * 161 + 3,)
    a = np.radians(12)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    moved = (lm - 0.5) @ rot.T * 1.3 + np.array([0.55, 0.48, 0.01])
    m = F.eye_mesh(moved)
    assert np.allclose(m[:-3], base[:-3], atol=1e-9)  # points in the head frame
    assert not np.allclose(m[-3:], base[-3:])  # the head angles see the roll


def test_eye_mesh_follows_the_iris():
    rng = np.random.default_rng(4)
    lm = _face(rng)
    moved = lm.copy()
    moved[468:478, 0] += 0.01  # both irises look sideways
    d = F.eye_mesh(moved) - F.eye_mesh(lm)
    changed = {F.MESH_INDICES[i // 3] for i in np.flatnonzero(np.abs(d[:-3]) > 1e-9)}
    assert changed == set(range(468, 478))


def test_gaze_features_length():
    rng = np.random.default_rng(5)
    x = F.gaze_features(_face(rng), None, 1920, 1080)
    assert x.shape == (F.FEATURE_DIM,)
    assert np.allclose(x[len(F.GAZE_FEATURES):], F.eye_mesh(_face(np.random.default_rng(5))))
