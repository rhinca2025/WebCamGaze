"""The gliding calibration: the plan, the records show_glide writes, and how the fit uses them."""

import threading

import numpy as np

from webcamgaze.gazemodel import CANDIDATES, base_variables, cross_validate_alphas
from webcamgaze.run import Timing, _ease, show_glide
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import BLACK, DARK, GREY, LIGHT, NullDisplay, glide_plan, serpentine

FAST = Timing(settle_s=0.05, glide_deg_s=200.0, glide_hz=60.0, glide_lag_s=0.03, glide_skip_s=0.0, stop_settle_s=0.03, stop_sample_s=0.06)


class Loop:
    error = None

    def __init__(self):
        self.recording = threading.Event()


def test_serpentine_visits_neighbours():
    g = ScreenGeometry()
    pts = serpentine(g, (0.1, 0.5, 0.9), (0.2, 0.8), first=5)
    assert [t.i for t in pts] == list(range(5, 11))
    xs = [round(t.x / g.width_px, 2) for t in pts]
    assert xs == [0.1, 0.5, 0.9, 0.9, 0.5, 0.1]


def test_glide_plan_phases():
    g = ScreenGeometry()
    with_heads = glide_plan(g, head_moves=True)
    assert [p.name for p in with_heads] == ["grey", "head-left", "head-right", "head-up", "head-down"]
    assert [p.background for p in with_heads] == [GREY, LIGHT, DARK, BLACK, GREY]
    assert len(with_heads[0].targets) == 16 and all(len(p.targets) == 9 and p.prompt for p in with_heads[1:])
    ids = [t.i for p in with_heads for t in p.targets]
    assert ids == list(range(len(ids)))  # one index per stop across the whole calibration
    free = glide_plan(g, head_moves=False)
    assert [(p.name, p.background, bool(p.prompt)) for p in free] == [("grey", GREY, False), ("light", LIGHT, False), ("dark", DARK, False)]


def test_ease_starts_and_ends_at_rest():
    assert _ease(0) == 0 and _ease(1) == 1 and abs(_ease(0.5) - 0.5) < 1e-12
    assert _ease(0.05) < 0.05 and _ease(0.95) > 0.95


def test_show_glide_records_stops_and_glides():
    g = ScreenGeometry()
    stops = serpentine(g, (0.2, 0.8), (0.3, 0.7), first=3)
    disp = NullDisplay()
    disp.background = LIGHT
    recs = show_glide(disp, Loop(), stops, g, FAST, 0, {"phase": "light"}, start=(g.width_px / 2, g.height_px / 2))
    kinds = [r["kind"] for r in recs]
    assert kinds.count("stop") == 4 and kinds.count("glide") > 4
    assert all(r["phase"] == "light" for r in recs)
    assert {b for _, _, b in disp.drawn} == {LIGHT}
    for stop in (r for r in recs if r["kind"] == "stop"):
        glides = [r for r in recs if r["kind"] == "glide" and r["group"] == stop["group"]]
        assert stop["group"] == stop["i"] and glides  # each stop has the glide that reached it
        assert all(r["t_off_ms"] <= stop["t_on_ms"] for r in glides)
        assert stop["t_on_ms"] <= stop["t_sample_ms"] < stop["t_off_ms"]
    for r in recs:
        if r["kind"] == "glide":  # the window is the time on screen, moved later by the eyes' lag
            assert abs((r["t_sample_ms"] - r["t_on_ms"]) - 30.0) < 1e-6
            assert r["t_sample_end_ms"] - r["t_sample_ms"] == r["t_off_ms"] - r["t_on_ms"]
    # The glide into the first stop starts at the centre and ends at the stop.
    first = [r for r in recs if r["group"] == 3 and r["kind"] == "glide"]
    assert abs(first[0]["x"] - g.width_px / 2) < abs(first[-1]["x"] - g.width_px / 2)


def test_cross_validation_can_score_only_still_frames():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.normal(size=(n, 30))
    b = base_variables(x)
    groups = np.repeat(np.arange(20), 20)
    y = np.column_stack([b[:, 0] * 5, b[:, 1] * 5])
    noisy = np.zeros(n, dtype=bool)
    noisy[::2] = True  # half the frames carry loose labels
    y_obs = y.copy()
    y_obs[noisy] += rng.normal(scale=3.0, size=(noisy.sum(), 2))
    cand = next(c for c in CANDIDATES if c.name == "lin")
    all_err = cross_validate_alphas(b, y_obs, groups, cand, (0.01,), 60.0)[0]
    still_err = cross_validate_alphas(b, y_obs, groups, cand, (0.01,), 60.0, score=~noisy)[0]
    assert still_err < all_err


def test_fixation_hold_steadies_a_fixation_and_follows_a_jump():
    from webcamgaze.filters import FixationHold, OneEuro2D, OneEuroParams

    rng = np.random.default_rng(1)
    noise = rng.normal(scale=0.6, size=(60, 2))
    off, on = OneEuro2D(OneEuroParams(min_cutoff_hz=3.0, fixation_deg=0)), OneEuro2D(OneEuroParams(min_cutoff_hz=3.0))
    a = np.array([off(5 + n[0], 3 + n[1], k / 30) for k, n in enumerate(noise)])
    b = np.array([on(5 + n[0], 3 + n[1], k / 30) for k, n in enumerate(noise)])
    assert np.std(b[20:], axis=0).sum() < 0.5 * np.std(a[20:], axis=0).sum()
    f = FixationHold(radius_deg=2.0, follow=0.05, settle=0)
    f(0, 0)
    assert f(10, 0) == (0, 0)  # one stray frame is ignored
    assert f(0.5, 0)[0] < 0.1
    f(10, 0)
    assert f(10, 0) == (10, 0)  # two in a row are a new fixation
    assert OneEuroParams(**{"min_cutoff_hz": 0.3, "beta": 0.01, "d_cutoff_hz": 1.0}).fixation_deg == 2.0  # old files
