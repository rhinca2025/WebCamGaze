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
