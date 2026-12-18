"""Two cameras: averaging, scoring, the live path, saving and refit."""

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import FakeCamera, moving_face_frames
from synth_gaze import synth_run
from webcamgaze.cli import build_parser, compact_phase1, main
from webcamgaze.evaluate import evaluate_dual, evaluate_run, fit_dual, predict_dual
from webcamgaze.filters import OneEuroParams
from webcamgaze.phase1 import calibrate_and_validate, check_second, load_active, load_second, open_session, refit
from webcamgaze.run import SECOND_DIR, DualEstimator, RunData, SecondFeed, Timing, fuse, fusion_weights
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import NullDisplay, calibration_targets, validation_targets

GEOM = ScreenGeometry()


def test_fusion_weights_favour_the_better_camera():
    w = fusion_weights([2.0, 4.0])
    assert abs(sum(w) - 1) < 1e-3 and abs(w[0] - 0.8) < 1e-3 and abs(w[1] - 0.2) < 1e-3
    assert fusion_weights([3.0, 3.0]) == [0.5, 0.5]
    assert fusion_weights([0.0, 1.0])[0] > 0.98  # a zero error does not divide by zero


def test_fuse_uses_what_is_there():
    assert fuse([(1.0, 2.0), (3.0, 6.0)], [0.75, 0.25]) == pytest.approx((1.5, 3.0))
    assert fuse([None, (3.0, 6.0)], [0.75, 0.25]) == pytest.approx((3.0, 6.0))
    assert fuse([(1.0, 2.0), None], [0.75, 0.25]) == pytest.approx((1.0, 2.0))
    assert fuse([None, None], [0.5, 0.5]) is None


@pytest.fixture(scope="module")
def dual_runs():
    def pair(kind, targets, seed):
        run = synth_run(kind, targets, GEOM, noise_px=0.6, seed=seed)
        run.second = synth_run(kind, targets, GEOM, noise_px=0.6, seed=seed + 100)
        return run

    cal = pair("calibration", calibration_targets(GEOM), 11)
    val = pair("validation", validation_targets(GEOM), 12)
    return cal, val


def test_averaging_two_views_steadies_the_gaze(dual_runs):
    cal, val = dual_runs
    models, weights, rep = fit_dual(cal, GEOM)
    assert set(rep) == {"camera1", "camera2", "weights"} and abs(sum(weights) - 1) < 1e-3
    still = OneEuroParams(fixation_deg=0)  # the fixation hold would flatten both to the same tiny jitter
    r = evaluate_dual(val, models, weights, GEOM, still)
    alone1 = evaluate_run(val, models[0], GEOM, still)
    alone2 = evaluate_run(val.second, models[1], GEOM, still)
    j = r["w4"]["median_rms_deg"]
    assert j < alone1["w4"]["median_rms_deg"] and j < alone2["w4"]["median_rms_deg"]
    assert r["w3"]["all_median_deg"] <= max(alone1["w3"]["all_median_deg"], alone2["w3"]["all_median_deg"])
    cams = r["cameras"]
    assert cams["weights"] == weights
    assert cams["camera1_alone"]["jitter_deg"] == alone1["w4"]["median_rms_deg"]
    assert cams["camera2_alone"]["all_deg"] == alone2["w3"]["all_median_deg"]
    assert cams["camera2_fps"] > 0


def test_one_view_missing_falls_back_to_the_other(dual_runs):
    cal, val = dual_runs
    models, weights, _ = fit_dual(cal, GEOM)
    second = val.second
    val.second = RunData(kind=second.kind, meta=dict(second.meta), targets=second.targets, frames=[], landmarks=np.zeros((0, second.landmarks.shape[1]), np.float32))
    try:
        raw, filt, valid = predict_dual(val, models, weights)
        raw1, _, valid1 = __import__("webcamgaze.evaluate", fromlist=["predict_run"]).predict_run(val, models[0])
        assert np.array_equal(valid, valid1)
        assert np.allclose(raw[valid], raw1[valid1])
    finally:
        val.second = second


def test_dual_estimator_averages_recent_second_view(dual_runs):
    cal, val = dual_runs
    models, weights, _ = fit_dual(cal, GEOM)
    est = DualEstimator(models, weights, GEOM)
    assert est.records_gaze and est.model is models[0]
    feed = est.second_feed()
    assert isinstance(feed, SecondFeed) and feed.records_gaze is False
    f0, face0 = val.features()
    f1, face1 = val.second.features()
    i = int(np.flatnonzero(face0 & face1)[40])
    alone = DualEstimator(models, weights, GEOM)
    px_alone, blink = alone.update(f0[i], 1.0)
    assert not blink
    assert feed.update(f1[i], 1.0) == (None, False)
    px, blink = est.update(f0[i], 1.0)
    assert not blink
    h0 = models[0].predict(f0[i][None])[0]
    h1 = models[1].predict(f1[i][None])[0]
    want = GEOM.to_px(*(weights[0] * h0 + weights[1] * h1))
    assert px[:2] == pytest.approx(want, abs=1e-6)  # first sample passes the filter unchanged
    # A second-camera estimate older than 50 ms is not used.
    est.reset()
    feed.update(f1[i], 1.0)
    px_late, _ = est.update(f0[i], 1.2)
    assert px_late == pytest.approx(px_alone, abs=1e-6)


def test_dual_run_saves_and_loads_second_view(dual_runs, tmp_path):
    _, val = dual_runs
    val.save(tmp_path / "v")
    assert (tmp_path / "v" / SECOND_DIR / "meta.json").exists()
    back = RunData.load(tmp_path / "v")
    assert back.second is not None and len(back.second.frames) == len(val.second.frames)
    assert np.allclose(back.second.landmarks, val.second.landmarks)
    single = RunData.load(tmp_path / "v" / SECOND_DIR)
    assert single.second is None


@pytest.fixture(scope="module")
def frames(portrait):
    return moving_face_frames(portrait, n=60)


def test_calibrate_and_validate_two_cameras(model, frames, tmp_path):
    geom = ScreenGeometry()
    timing = Timing(settle_s=0.05, sample_s=0.25, start_delay_s=0.05, click_min_s=0.3, click_floor_s=0.0, click_window_s=0.3, click_gap_s=0.0)
    display = NullDisplay()
    cam, cam2 = FakeCamera(frames, fps=30), FakeCamera(frames[::-1], fps=30)
    with open_session(None, geom, None, display, camera=cam, camera2=cam2) as s:
        res = calibrate_and_validate(s, geom, timing, OneEuroParams(), flash=False, start_timeout_s=20)
    cal, val = res["calibration"], res["validation"]
    assert "camera2" in cal and abs(sum(cal["weights"]) - 1) < 1e-3
    assert set(val["cameras"]) >= {"weights", "camera1_alone", "camera2_alone", "camera2_fps"}
    cal_run = RunData.load(Path(cal["run"]))
    assert cal_run.second is not None and len(cal_run.second.frames) > 28 * 3
    assert len(cal_run.second.targets) == len(cal_run.targets)
    assert cal_run.meta.get("second_camera") and cal_run.second.meta.get("view") == "second camera"
    val_run = RunData.load(Path(val["run"]))
    assert val_run.second is not None
    assert any("x" in f for f in val_run.frames) and not any("x" in f for f in val_run.second.frames)

    second = load_second()
    assert second is not None
    m2, cam2_saved, weights = second
    assert weights == cal["weights"] and cam2_saved["width"] == frames[0].shape[1]
    assert check_second(second, dict(cam2_saved)) == []
    assert check_second(second, {**cam2_saved, "width": 99}) != []
    load_active()  # the first camera's calibration still loads on its own

    r = refit(Path(cal["run"]), [Path(val["run"])], None, OneEuroParams())
    assert r["validations"][0]["w3"]["all_median_deg"] == val["w3"]["all_median_deg"]
    assert "camera2" in r["calibration"]
    out = tmp_path / "refit.json"
    assert main(["refit", cal["run"], val["run"], "--out", str(out)]) == 0
    assert "camera2" in json.loads(out.read_text())["calibration"]

    # The drift report gives each camera's conditions and every model's error in each check.
    dr = tmp_path / "drift.json"
    assert main(["drift-report", cal["run"], val["run"], "--out", str(dr)]) == 0
    rep = json.loads(dr.read_text())
    assert [c["camera"] for c in rep["cameras"]] == ["camera 1", "camera 2"]
    cam = rep["cameras"][0]
    assert len(cam["conditions"]["checks"]) == 1 and "yaw" in cam["conditions"]["calibration"]
    assert cam["models"] and all(len(m["checks"]) == 1 and "after_offset_deg" in m["checks"][0] for m in cam["models"])


def test_parser_second_camera_options():
    p = build_parser()
    for cmd in ("phase1", "calibrate", "validate", "try"):
        a = p.parse_args([cmd, "--camera", "0", "--camera2", "1", "--size2", "1280x720"])
        assert (a.camera2, a.size2) == (1, "1280x720")
        assert p.parse_args([cmd]).camera2 is None


def test_same_camera_twice_is_refused():
    from webcamgaze.cli import _cfg2

    a = build_parser().parse_args(["phase1", "--camera", "1", "--camera2", "1"])
    with pytest.raises(RuntimeError, match="different camera"):
        _cfg2(a)


def test_compact_phase1_shows_both_cameras():
    region = {"median_deg": 2.1, "raw_median_deg": 2.6, "p80_deg": 3.0, "bias_h_deg": 0.1, "bias_v_deg": -0.4, "median_px_at_centre_scale": 81}
    alone = {"centre_deg": 2.4, "outer_deg": 3.9, "all_deg": 3.1, "jitter_deg": 1.3, "w3_pass": True, "w4_pass": False}
    s = {
        "system": {"webcamgaze": "0.2.3", "os": "Windows", "python": "3.13", "mediapipe": "1.4", "opencv": "5.1"},
        "setup": "Screen 3440x1440",
        "calibration": {"frames_used": 800, "frames_in_windows": 840, "model": "quad", "alpha": 0.01, "cv_median_deg": 2.2, "fit_median_deg": 1.9,
                        "weights": [0.6, 0.4],
                        "camera2": {"model": "lin", "alpha": 0.1, "cv_median_deg": 2.7, "fit_median_deg": 2.4, "eye_width_px": 70.0}},
        "validation": {
            "w3": {"pass": True, "centre": region, "outer": region, "frames_used": 600, "frames_in_windows": 630},
            "w4": {"pass": True, "median_rms_deg": 0.8, "worst_rms_deg": 1.1},
            "w5": {"pass": True, "capture_to_gaze_ms": {"p50": 27, "p95": 40}, "tracker_ms": {"p50": 21, "p95": 29}, "fps": 29.9},
            "points": [{"x": 1, "y": 2, "median_deg": 4.0}],
            "cameras": {"weights": [0.6, 0.4], "camera1_alone": alone, "camera2_alone": alone, "camera2_fps": 24.0,
                        "camera2_tracker_ms": {"p50": 30, "p95": 40}},
        },
    }
    text = compact_phase1(s)
    assert "Camera 2" in text and "Alone" in text and "0.6" in text


def test_camera_snapshot_is_labelled(frames, tmp_path, monkeypatch):
    import cv2

    import webcamgaze.camera as camera_mod
    from webcamgaze.camera import CameraConfig
    from webcamgaze.cli import _snapshot

    monkeypatch.setattr(camera_mod, "Camera", lambda cfg, mode="latest": FakeCamera(frames, fps=30))
    path = _snapshot(CameraConfig(index=1), tmp_path / "pics")
    assert Path(path).name == "camera-1.jpg"
    img = cv2.imread(str(path))
    assert img.shape[:2] == frames[0].shape[:2]
    assert build_parser().parse_args(["cameras", "--snapshot"]).snapshot


def test_try_uses_the_calibrated_cameras_when_none_are_given():
    from webcamgaze.cli import _cfg2, _use_saved_camera

    a = build_parser().parse_args(["try"])
    assert (a.camera, a.width) == (0, 1280) and a._camera_given == set()
    _use_saved_camera(a, {"index": 1, "backend": "dshow", "width": 1920, "height": 1080, "fourcc": "MJPG"})
    assert (a.camera, a.width, a.height, a.backend) == (1, 1920, 1080, "dshow")
    assert _cfg2(a, {"index": 0, "width": 1920, "height": 1080}).index == 0  # no clash with the second camera
    b = build_parser().parse_args(["try", "--camera", "2", "--width", "640"])
    _use_saved_camera(b, {"index": 1, "width": 1920, "height": 1080})
    assert (b.camera, b.width, b.height) == (2, 640, 1080)  # what you give wins
