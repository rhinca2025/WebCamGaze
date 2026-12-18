"""Click correction: learning the offset, ignoring stray clicks, following a real change."""

import numpy as np

from webcamgaze.adapt import ClickAdapter, ClickOffset
from webcamgaze.run import _corrected
from webcamgaze.screen import ScreenGeometry


def _click(c, target, gain=(1.0, 1.0), shift=(0.0, 0.0)):
    t = np.asarray(target, dtype=float)
    return c.update(np.asarray(gain) * t + np.asarray(shift), t)


def test_offset_follows_clicks_and_ignores_stray_ones():
    c = ClickOffset()
    for _ in range(6):
        _click(c, [0.0, 0.0], shift=[0.5, -7.0])
    assert np.allclose(c.offset, [0.5, -7.0], atol=0.1)
    assert not c.update([15.0, 5.0], [0.0, 0.0])  # clicked without looking: ignored
    assert np.allclose(c.offset, [0.5, -7.0], atol=0.1)
    assert not c.update([45.0, 0.0], [0.0, 0.0])  # beyond any plausible offset
    assert c.ignored == 2


def test_learns_a_scale_from_clicks_across_the_screen():
    # Sitting closer than at calibration: the gaze reaches 20% too far left and right.
    c = ClickOffset()
    targets = [[30, 0], [-30, 2], [15, -8], [-20, 8], [0, 0], [28, -5], [-25, 5], [10, 3], [-12, -3], [22, 6]]
    for t in targets * 2:
        _click(c, t, gain=(1.2, 1.0), shift=(0.0, -6.5))
    assert c.ignored == 0
    assert abs(c.gain[0] - 1 / 1.2) < 0.03 and abs(c.gain[1] - 1.0) < 0.05
    for t in ([30.0, 0.0], [-30.0, 5.0], [0.0, 0.0]):
        assert np.allclose(c.apply(1.2 * t[0], t[1] - 6.5), t, atol=0.6)


def test_offset_jumps_when_several_far_clicks_agree():
    c = ClickOffset()
    for _ in range(4):
        _click(c, [0.0, 0.0])
    assert not c.update([0.0, 13.0], [0.0, 0.0])
    assert not c.update([0.3, 13.2], [0.0, 0.0])
    assert c.update([-0.2, 12.9], [0.0, 0.0])  # three in a row agree: the setup changed
    assert np.allclose(c.offset, [0.0, 13.0], atol=0.3)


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
    a.offset.shift = np.array([-2.0, 3.0])
    assert _corrected(None, 5.0, 5.0) == (5.0, 5.0)
    assert _corrected(a, 5.0, 5.0) == (3.0, 8.0)
    assert len(a._hist) == 1 and a._hist[0][1:] == (5.0, 5.0)  # history keeps the gaze before correction


def test_saved_offset_round_trips(tmp_path):
    geom = ScreenGeometry()
    a = ClickAdapter(geom)
    a.offset.update([1.0, -2.0], [0.0, 0.0])
    a.save(tmp_path / "o.json")
    b = ClickAdapter.load_offset(tmp_path / "o.json")
    assert b is not None and np.allclose(b.offset, [1.0, -2.0]) and b.accepted == 1
    assert np.allclose(b.apply(11.0, 8.0), a.offset.apply(11.0, 8.0)) and len(b.points) == 1


def test_offset_files_from_0_2_12_still_load(tmp_path):
    import json

    (tmp_path / "o.json").write_text(json.dumps({"offset_deg": [1.0, -2.0], "accepted": 5, "ignored": 1}))
    b = ClickAdapter.load_offset(tmp_path / "o.json")
    assert b is not None and np.allclose(b.apply(1.0, -2.0), (0.0, 0.0))
    assert ClickAdapter.load_offset(tmp_path / "missing.json") is None


def test_blas_threads_are_capped_unless_set():
    import os

    import webcamgaze

    assert 1 <= webcamgaze.BLAS_THREADS_DEFAULT <= 4
    assert os.environ.get("OPENBLAS_NUM_THREADS")
