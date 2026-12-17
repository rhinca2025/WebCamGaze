"""Click correction: learning the offset, ignoring stray clicks, following a real change."""

import numpy as np

from webcamgaze.adapt import ClickAdapter, ClickOffset
from webcamgaze.run import _corrected
from webcamgaze.screen import ScreenGeometry


def test_offset_follows_clicks_and_ignores_stray_ones():
    c = ClickOffset()
    for _ in range(6):
        c.update([0.5, -7.0])
    assert np.allclose(c.offset, [0.5, -7.0], atol=0.1)
    assert not c.update([10.0, 5.0])  # clicked without looking: ignored
    assert np.allclose(c.offset, [0.5, -7.0], atol=0.1)
    assert not c.update([30.0, 0.0])  # beyond any plausible offset
    assert c.ignored == 2


def test_offset_jumps_when_several_far_clicks_agree():
    c = ClickOffset()
    for _ in range(4):
        c.update([0.0, 0.0])
    assert not c.update([0.0, 8.0])
    assert not c.update([0.3, 8.2])
    assert c.update([-0.2, 7.9])  # three in a row agree: the setup changed
    assert np.allclose(c.offset, [0.03, 8.03], atol=0.05)


def test_adapter_takes_gaze_just_before_the_click():
    geom = ScreenGeometry()
    a = ClickAdapter(geom)
    tx, ty = geom.to_deg(1000, 500)
    for k in range(20):
        a.observe(tx + 1.0, ty - 6.0, t=10.0 + k * 0.033)
    assert a.click(1000, 500, t=10.0 + 19 * 0.033)
    assert np.allclose(a.apply(tx + 1.0, ty - 6.0), (tx, ty), atol=1e-6)
    assert not a.click(1000, 500, t=100.0)  # no gaze near that time
    assert a.offset.accepted == 1


def test_estimators_record_then_correct():
    geom = ScreenGeometry()
    a = ClickAdapter(geom, ClickOffset())
    a.offset.offset = np.array([2.0, -3.0])
    assert _corrected(None, 5.0, 5.0) == (5.0, 5.0)
    assert _corrected(a, 5.0, 5.0) == (3.0, 8.0)
    assert len(a._hist) == 1 and a._hist[0][1:] == (5.0, 5.0)  # history keeps the gaze before correction


def test_saved_offset_round_trips(tmp_path):
    geom = ScreenGeometry()
    a = ClickAdapter(geom)
    a.offset.update([1.0, -2.0])
    a.save(tmp_path / "o.json")
    b = ClickAdapter.load_offset(tmp_path / "o.json")
    assert b is not None and np.allclose(b.offset, [1.0, -2.0]) and b.accepted == 1
    assert ClickAdapter.load_offset(tmp_path / "missing.json") is None


def test_blas_threads_are_capped_unless_set():
    import os

    import webcamgaze

    assert 1 <= webcamgaze.BLAS_THREADS_DEFAULT <= 4
    assert os.environ.get("OPENBLAS_NUM_THREADS")
