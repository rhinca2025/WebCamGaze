"""The live Phase 1 path end to end with a simulated camera and no window.

MediaPipe tracks a real (still) face, so the eyes never move and the scores mean
nothing; this checks that targets, tracking, saving, fitting, the live estimator
and scoring are wired together, and that `wcg refit` reproduces the run.
"""

import json

import pytest

from conftest import FakeCamera, moving_face_frames
from webcamgaze.cli import build_parser, compact_phase1, main
from webcamgaze.filters import OneEuroParams
from webcamgaze.phase1 import calibrate_and_validate, load_active, open_session, refit
from webcamgaze.run import RunData, Timing
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import NullDisplay


@pytest.fixture(scope="module")
def frames(portrait):
    return moving_face_frames(portrait, n=60)


def test_calibrate_and_validate_offline(model, frames, tmp_path, monkeypatch):
    geom = ScreenGeometry()
    timing = Timing(settle_s=0.05, sample_s=0.25, start_delay_s=0.05, click_min_s=0.3, click_floor_s=0.0, click_window_s=0.3, click_gap_s=0.0)
    display = NullDisplay()  # presses Space at every poll, so each calibration dot is confirmed at click_min_s
    cam = FakeCamera(frames, fps=30)
    with open_session(None, geom, None, display, camera=cam) as s:
        res = calibrate_and_validate(s, geom, timing, OneEuroParams(), flash=True, start_timeout_s=20)
    cal, val = res["calibration"], res["validation"]
    assert cal["frames_with_face"] > 28 * 3
    cal_run = RunData.load(__import__("pathlib").Path(cal["run"]))
    heads = [t["head"] for t in cal_run.targets]
    assert len(heads) == 28 + 4 * 9 and heads[:28] == ["natural"] * 28
    assert [heads[28 + 9 * k] for k in range(4)] == ["left", "right", "up", "down"]
    assert cal_run.meta["head_moves"] is True and cal_run.meta["click_confirm"] is True
    for t in cal_run.targets:  # click-confirmed: the window ends at the click, which ended the dot
        assert t["t_on_ms"] <= t["t_sample_ms"] < t["t_sample_end_ms"] <= t["t_click_ms"] <= t["t_off_ms"]
        assert t["t_click_ms"] - t["t_on_ms"] >= 300
    assert val["w5"]["capture_to_gaze_ms"]["p95"] > 0
    assert len(val["points"]) == 21
    assert "flash" in val  # ran; a still photo cannot show the flash, so it reports why
    assert "fill200" in display.calls and display.calls[-1] == "close"

    # The saved calibration loads, and refit from the saved runs matches the live scores.
    m, g, camera, params = load_active()
    assert g == geom and camera["width"] == frames[0].shape[1]
    r = refit(__import__("pathlib").Path(cal["run"]), [__import__("pathlib").Path(val["run"])], None, params)
    assert r["validations"][0]["w3"]["all_median_deg"] == val["w3"]["all_median_deg"]
    run = RunData.load(__import__("pathlib").Path(val["run"]))
    assert run.meta["kind"] == "validation" and len(run.landmarks) == len(run.frames)
    assert not any("t_click_ms" in t for t in run.targets)  # the check stays timed
    assert any("x" in f for f in run.frames)  # the live estimator produced gaze points

    # CLI refit on the same folders.
    out = tmp_path / "refit.json"
    assert main(["refit", cal["run"], val["run"], "--out", str(out)]) == 0
    assert json.loads(out.read_text())["calibration"]["model"]


def test_glide_calibration_offline(model, frames, tmp_path):
    geom = ScreenGeometry()
    timing = Timing(settle_s=0.05, sample_s=0.2, start_delay_s=0.05, glide_deg_s=300.0, glide_hz=60.0, glide_lag_s=0.03,
                    glide_skip_s=0.0, stop_settle_s=0.05, stop_sample_s=0.2, glide_intro_s=0.05)  # fmt: skip
    display = NullDisplay()
    cam = FakeCamera(frames, fps=30)
    with open_session(None, geom, None, display, camera=cam) as s:
        res = calibrate_and_validate(s, geom, timing, OneEuroParams(), flash=False, start_timeout_s=20, head_moves=False, glide=True)
    cal = res["calibration"]
    cal_run = RunData.load(__import__("pathlib").Path(cal["run"]))
    assert cal_run.meta["calibration_style"] == "glide" and cal_run.meta["click_confirm"] is False
    stops = [t for t in cal_run.targets if t["kind"] == "stop"]
    assert [t["phase"] for t in stops] == ["grey"] * 16 + ["light"] * 9 + ["dark"] * 9
    assert {b for _, _, b in display.drawn} >= {110, 235, 45, 40}  # each round on its own brightness, then the check
    assert cal["frames_gliding"] > 0 and cal["frames_used"] > cal["frames_gliding"]
    assert len(res["validation"]["points"]) == 21


def test_parser_has_phase1_commands():
    p = build_parser()
    a = p.parse_args(["phase1", "--camera", "1"])
    assert (a.drift_minutes, a.distance_cm, a.settle, a.sample) == (15.0, 60.0, 1.0, 1.0)
    assert a.no_head_moves is False and p.parse_args(["calibrate", "--no-head-moves"]).no_head_moves
    assert a.timed_dots is False and p.parse_args(["phase1", "--timed-dots"]).timed_dots
    assert a.dots == "glide" and p.parse_args(["calibrate", "--dots", "click"]).dots == "click"
    for cmd in ("calibrate", "validate", "try"):
        assert p.parse_args([cmd]).cmd == cmd
    assert p.parse_args(["refit", "a", "b", "c"]).validation == ["b", "c"]


def test_compact_phase1_renders():
    region = {"median_deg": 2.1, "raw_median_deg": 2.6, "p80_deg": 3.0, "bias_h_deg": 0.1, "bias_v_deg": -0.4, "median_px_at_centre_scale": 81}
    s = {
        "system": {"webcamgaze": "0.1.0", "os": "Windows", "python": "3.13", "mediapipe": "1.4", "opencv": "5.1"},
        "setup": "Screen 3440x1440",
        "calibration": {"frames_used": 800, "frames_in_windows": 840, "model": "quad", "alpha": 0.01, "cv_median_deg": 2.2, "fit_median_deg": 1.9},
        "validation": {
            "w3": {"pass": True, "centre": region, "outer": region, "frames_used": 600, "frames_in_windows": 630},
            "w4": {"pass": True, "median_rms_deg": 0.4, "worst_rms_deg": 0.8},
            "w5": {"pass": True, "capture_to_gaze_ms": {"p50": 27, "p95": 40}, "tracker_ms": {"p50": 21, "p95": 29}, "fps": 29.9},
            "flash": {"measured": True, "screen_to_frame_ms": {"p50": 90}},
            "points": [{"x": 1, "y": 2, "median_deg": 4.0}, {"x": 3, "y": 4, "median_deg": 1.0}],
        },
        "w6": {"pass": True, "minutes": 15, "before_deg": 2.1, "after_deg": 2.5, "growth_deg": 0.4, "centre_after_deg": 2.3, "outer_after_deg": 2.8},
    }
    text = compact_phase1(s)
    for want in ("W3 PASS", "W4 PASS", "W5 PASS", "W6 PASS", "(1,2) 4.0 deg"):
        assert want in text
