import math

import numpy as np

from synth_gaze import synth_run
from webcamgaze.evaluate import drift, evaluate_run, fit_from_run
from webcamgaze.filters import OneEuro2D, OneEuroParams
from webcamgaze.gazemodel import GazeModel, angular_errors
from webcamgaze.screen import ScreenGeometry, angle_between_deg, build_geometry
from webcamgaze.targets import CALIB_COLS, calibration_targets, validation_targets

GEOM = ScreenGeometry()


def test_geometry_matches_plan():
    assert abs(GEOM.width_cm - 93.7) < 0.1 and abs(GEOM.height_cm - 39.2) < 0.1
    assert 38 <= GEOM.px_per_deg_centre() <= 39  # plan: about 38 px per degree at 60 cm
    for x, y in ((0, 0), (1720, 720), (3440, 1440), (100, 1300)):
        h, v = GEOM.to_deg(x, y)
        x2, y2 = GEOM.to_px(h, v)
        assert abs(x2 - x) < 1e-6 and abs(y2 - y) < 1e-6
    h, _ = GEOM.to_deg(0, 720)
    assert 37 < -h < 39  # edges about 38 degrees off-axis
    assert GEOM.region(1720) == "centre" and GEOM.region(100) == "outer" and GEOM.region(3300) == "outer"
    # 3 deg at the centre is about 115 px
    assert abs(GEOM.angle_between_px((1720, 720), (1720 + 115, 720)) - 3.0) < 0.05
    assert abs(angle_between_deg(0, 0, 3, 4) - 5.0) < 0.05


def test_build_geometry_defaults_off_windows():
    g = build_geometry((2560, 1440), None, 70)
    assert g.width_px == 2560 and abs(g.width_cm - 2560 * 0.02724) < 1e-9 and g.distance_cm == 70


def test_grids_follow_plan():
    cal = calibration_targets(GEOM)
    val = validation_targets(GEOM)
    assert len(cal) == 28 and len(val) == 21
    xs = sorted({round(t.x) for t in cal})
    assert xs == [round(c * 3440) for c in CALIB_COLS]
    assert not ({(round(t.x), round(t.y)) for t in cal} & {(round(t.x), round(t.y)) for t in val})
    assert [t.i for t in cal] == list(range(28))
    assert calibration_targets(GEOM) == cal  # repeatable order
    regions = [GEOM.region(t.x) for t in val]
    assert regions.count("centre") == 9 and regions.count("outer") == 12


def test_one_euro_smooths_fixation_and_follows_saccade():
    f = OneEuro2D(OneEuroParams())
    rng = np.random.default_rng(1)
    out = [f(rng.normal(0, 1.0), rng.normal(0, 1.0), k / 30) for k in range(300)]
    assert np.std(np.array(out[60:])) < 0.5  # 1 deg jitter well damped
    f.reset()
    for k in range(30):
        f(0.0, 0.0, k / 30)
    t = 30
    for k in range(5):  # 20 degree jump; within 5 frames (170 ms) most of it is through
        h, _ = f(20.0, 0.0, (t + k) / 30)
    assert h > 15


def test_angular_errors_vectorised():
    e = angular_errors(np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[3.0, 4.0], [10.0, 0.0]]))
    assert abs(e[0] - 5.0) < 0.05 and e[1] < 1e-9


def test_fit_and_score_synthetic_eyes():
    cal = synth_run("calibration", calibration_targets(GEOM), GEOM, noise_px=0.2, seed=1)
    val = synth_run("validation", validation_targets(GEOM), GEOM, noise_px=0.2, seed=2)
    model, rep = fit_from_run(cal, GEOM)
    assert rep["targets"] if "targets" in rep else True
    assert model.info["targets"] == 28
    assert model.info["cv_median_deg"] < 1.5
    r = evaluate_run(val, model, GEOM)
    assert r["w3"]["pass"], r["w3"]
    assert r["w3"]["centre"]["median_deg"] < 1.5
    assert r["w4"]["pass"] and r["w4"]["median_rms_deg"] < 1.0
    assert r["w5"]["pass"] and r["w5"]["capture_to_gaze_ms"]["p95"] == 30.0
    assert len(r["points"]) == 21 and all(p["frames"] > 20 for p in r["points"])
    # Model survives a JSON round trip unchanged.
    m2 = GazeModel.from_dict(model.to_dict())
    feats, face = val.features()
    assert np.allclose(m2.predict(feats[face]), model.predict(feats[face]))


def test_noise_and_bias_fail_the_gates():
    cal = synth_run("calibration", calibration_targets(GEOM), GEOM, noise_px=0.2, seed=3)
    model, _ = fit_from_run(cal, GEOM)
    shifted = synth_run("validation", validation_targets(GEOM), GEOM, noise_px=0.2, seed=4, bias_deg=(5.0, 0.0), gaze_ms=95.0)
    r = evaluate_run(shifted, model, GEOM)
    assert not r["w3"]["pass"] and r["w3"]["centre"]["median_deg"] > 3.0
    assert r["w3"]["centre"]["bias_h_deg"] > 3.0  # sign: estimate to the right of the dot
    assert not r["w5"]["pass"]
    noisy = synth_run("validation", validation_targets(GEOM), GEOM, noise_px=4.0, seed=5)
    rn = evaluate_run(noisy, model, GEOM)
    assert rn["w4"]["median_rms_deg"] > r["w4"]["median_rms_deg"]


def test_blinks_are_skipped():
    cal = synth_run("calibration", calibration_targets(GEOM), GEOM, noise_px=0.2, seed=6, blink_every=10)
    model, rep = fit_from_run(cal, GEOM)
    assert rep["frames_used"] < rep["frames_with_face"]  # blink frames dropped from the fit
    val = synth_run("validation", validation_targets(GEOM), GEOM, noise_px=0.2, seed=7, blink_every=10)
    r = evaluate_run(val, model, GEOM)
    assert r["w3"]["pass"]


def test_drift_gate():
    before = {"w3": {"all_median_deg": 2.0, "centre": {"median_deg": 1.8}, "outer": {"median_deg": 2.4}}}
    after = {"w3": {"all_median_deg": 3.2, "centre": {"median_deg": 3.0}, "outer": {"median_deg": 3.5}}}
    d = drift(before, after, 15)
    assert not d["pass"] and math.isclose(d["growth_deg"], 1.2)
    assert drift(before, before, 15)["pass"]


def test_head_position_models_are_not_chosen_but_still_load():
    from dataclasses import replace

    from webcamgaze.gazemodel import CANDIDATES, RETIRED_CANDIDATES

    assert not any({"tx", "ty", "tz"} & set(c.quad + c.lin) for c in CANDIDATES)
    cal = synth_run("calibration", calibration_targets(GEOM), GEOM, noise_px=0.2, seed=1)
    model, rep = fit_from_run(cal, GEOM)
    assert model.candidate in {c.name for c in CANDIDATES}
    assert not any(k.startswith(c.name + "@") for c in RETIRED_CANDIDATES for k in model.info.get("cv_scores", {}))
    # A calibration saved before the change (a retired model) still loads and predicts.
    old = replace(model, candidate=RETIRED_CANDIDATES[0].name)
    d = old.to_dict()
    assert GazeModel.from_dict(d)._cand().name == "quad+pos"


def test_head_move_rounds_keep_accuracy_when_posture_shifts():
    """With the head following the eyes, a 2.5-degree change in head pitch after
    calibration throws a natural-only fit off; the head-move rounds fix that."""
    from webcamgaze.targets import HEAD_MOVES, head_move_targets

    geom = build_geometry((3440, 1440), None, 60.0)
    offsets = {"left": (-8, 0), "right": (8, 0), "up": (0, 6), "down": (0, -6)}
    natural = calibration_targets(geom)
    targets, offs = list(natural), [(0.0, 0.0)] * len(natural)
    for n, (name, _) in enumerate(HEAD_MOVES, start=1):
        t = head_move_targets(geom, n, first=len(targets))
        targets += t
        offs += [offsets[name]] * len(t)
    assert [t.i for t in targets] == list(range(len(targets)))
    cal_nat = synth_run("calibration", natural, geom, seed=1, head_noise_deg=0.2)
    cal_head = synth_run("calibration", targets, geom, seed=1, head_noise_deg=0.2, head_offsets=offs)
    vt = validation_targets(geom)
    val = synth_run("validation", vt, geom, seed=2, head_noise_deg=0.2, head_offsets=[(0.0, 2.5)] * len(vt))
    err = {}
    for name, cal in (("natural", cal_nat), ("head", cal_head)):
        model, _ = fit_from_run(cal, geom)
        err[name] = evaluate_run(val, model, geom)["w3"]["centre"]["median_deg"]
    # With only the hand-made models, head-move rounds cut the error by more than
    # 40%; the eye-mesh model already copes with this synthetic shift, so the
    # rounds must at least not make it worse.
    assert err["head"] < 0.6
    assert err["head"] <= err["natural"]


def test_click_window_ends_before_the_click():
    from webcamgaze.run import Timing

    tm = Timing()  # floor 0.6 s, window 0.8 s, gap 0.1 s
    assert tm.click_window_ms(1000.0, 3000.0) == (2200.0, 2900.0)  # a slow click: the 0.8 s before it
    assert tm.click_window_ms(1000.0, 2000.0) == (1600.0, 1900.0)  # an early click: never before eyes arrive
    s, e = tm.click_window_ms(1000.0, 1650.0)
    assert s == e == 1600.0  # a click inside the floor gives an empty window, not a negative one


def test_window_labels_use_sample_end_when_present():
    from webcamgaze.evaluate import _window_labels

    run = synth_run("calibration", calibration_targets(GEOM)[:3], GEOM, seed=3)
    full = (_window_labels(run) >= 0).sum()
    for tg in run.targets:
        tg["t_sample_end_ms"] = tg["t_sample_ms"] + 400.0  # click 0.4 s into the old 1 s window
    part = _window_labels(run)
    t = np.array([f["t_ms"] for f in run.frames])
    for k, tg in enumerate(run.targets):
        assert (t[part == k] < tg["t_sample_end_ms"]).all()
    assert 0 < (part >= 0).sum() < 0.5 * full


def test_display_reports_a_mouse_click_once():
    from webcamgaze.targets import CLICK, ESC, OpenCvDisplay

    class Cv2Stub:
        EVENT_LBUTTONDOWN = 1
        keys: list[int] = []

        def waitKey(self, ms):
            return self.keys.pop(0) if self.keys else -1

    d = OpenCvDisplay(GEOM)
    d._cv2 = Cv2Stub()
    assert d.poll() == 255  # nothing pressed
    d._on_mouse(0, 5, 5, 0, None)  # mouse moved: ignored
    assert d.poll() == 255
    d._on_mouse(1, 5, 5, 0, None)
    assert d.poll() == CLICK and d.poll() == 255  # reported once
    d._on_mouse(1, 5, 5, 0, None)
    d._cv2.keys = [ESC]
    assert d.poll() == ESC  # a key pressed at the same time wins; the click is dropped


def test_eye_mesh_model_competes_saves_and_loads():
    import json

    from webcamgaze.gazemodel import FORMAT_VERSION, fit_model

    cal = synth_run("calibration", calibration_targets(GEOM), GEOM, noise_px=0.2, seed=1)
    model, _ = fit_from_run(cal, GEOM)
    assert any(k.startswith("eyemesh@") for k in model.info["cv_scores"])
    d = json.loads(json.dumps(model.to_dict()))
    again = GazeModel.from_dict(d)
    feats, face = cal.features()
    assert np.allclose(again.predict(feats[face]), model.predict(feats[face]))
    # Files from before the eye-mesh features ask for a new calibration.
    old = dict(d, format=FORMAT_VERSION - 1, features=d["features"][:-1])
    try:
        GazeModel.from_dict(old)
    except ValueError as e:
        assert "calibrate again" in str(e)
    else:
        raise AssertionError("old calibration loaded")
    # Rows without the eye-mesh block still fit, with the hand-made models only.
    from webcamgaze.evaluate import _window_labels

    lab = _window_labels(cal)
    use = face & (lab >= 0)
    y = np.array([GEOM.to_deg(cal.targets[k]["x"], cal.targets[k]["y"]) for k in lab[use]])
    short = fit_model(feats[use][:, :14], y, lab[use])
    assert short.candidate != "eyemesh"
    assert not any(k.startswith("eyemesh@") for k in short.info["cv_scores"])


def test_blink_hold_covers_the_frames_after_a_blink():
    from webcamgaze.filters import BLINK_HOLD_S, BlinkHold

    h = BlinkHold()
    assert h(False, 0.0) is False
    assert h(True, 1.0) is True
    assert h(False, 1.0 + BLINK_HOLD_S / 2) is True  # lids still opening
    assert h(False, 1.0 + BLINK_HOLD_S + 0.01) is False
    h(True, 2.0)
    h.reset()
    assert h(False, 2.01) is False


def test_fast_cross_validation_matches_refitting_each_fold():
    import math

    import numpy as np

    from webcamgaze import gazemodel as gm

    rng = np.random.default_rng(3)
    n, groups = 600, np.repeat(np.arange(20), 30)
    b = rng.normal(size=(n, len(gm.BASE_VARS))) * rng.uniform(0.5, 3, len(gm.BASE_VARS)) + rng.normal(size=len(gm.BASE_VARS))
    y = np.column_stack([b[:, 0] * 8 + b[:, 3] * 2, b[:, 1] * 5]) + rng.normal(scale=0.5, size=(n, 2))
    cand = gm.CANDIDATES[1]

    def slow(alpha):
        errs = []
        for g in np.unique(groups):
            test = groups == g
            p = gm._fit(b[~test], y[~test], cand, alpha)
            errs.append(gm.angular_errors(gm._predict(b[test], *p[:2], cand, *p[2:]), y[test]))
        return float(np.median(np.concatenate(errs)))

    fast = gm.cross_validate_alphas(b, y, groups, cand, gm.ALPHAS, 60.0)
    for alpha, f in zip(gm.ALPHAS, fast):
        assert math.isclose(f, slow(alpha), rel_tol=0.05), (alpha, f, slow(alpha))


def test_fit_runs_on_its_own_thread_while_the_window_counts():
    import time

    import pytest

    from webcamgaze.phase1 import fit_while_showing
    from webcamgaze.targets import NullDisplay

    d, logs = NullDisplay(), []
    assert fit_while_showing(d, lambda: (time.sleep(1.2), 42)[1], logs.append) == 42
    assert d.calls.count("message") >= 2 and logs[0].startswith("Fitting took")

    def boom():
        raise ValueError("bad fit")

    with pytest.raises(ValueError, match="bad fit"):
        fit_while_showing(NullDisplay(), boom, logs.append)
