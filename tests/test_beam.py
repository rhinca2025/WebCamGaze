"""Beam Eye Tracker as a gaze source, with a stand-in for Eyeware's SDK.

The real SDK is proprietary and installed by the user, so nothing here imports
it. The stand-in follows the documented Python API: API(name, viewport),
wait_for_new_tracking_state_set, get_latest_tracking_state_set,
user_state().unified_screen_gaze with point_of_regard, unbounded_point_of_regard
and confidence, and NULL_DATA_TIMESTAMP().
"""

import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from webcamgaze import beam
from webcamgaze.cli import build_parser, compact_beam, main
from webcamgaze.evaluate import evaluate_beam_run
from webcamgaze.phase1 import beam_check, beam_validate
from webcamgaze.run import RunData, Timing
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import NullDisplay

NULL = -1.0


class FakeTimestamp:
    def __init__(self, v):
        self.value = v


class FakeSDK:
    """Module-shaped stand-in. Gaze follows the dot the display shows, plus an offset."""

    Point = staticmethod(lambda x, y: SimpleNamespace(x=x, y=y))

    def __init__(self, display, offset_px=(0.0, 0.0), noise_px=4.0, hz=60.0, conf=3, lost_every=0):
        self.display, self.offset, self.noise, self.hz, self.conf, self.lost_every = display, offset_px, noise_px, hz, conf, lost_every
        self.rng = np.random.default_rng(1)
        self.t0 = time.perf_counter()
        self.n = 0
        self.lock = threading.Lock()
        self.viewport = None

    def NULL_DATA_TIMESTAMP(self):  # noqa: N802 (SDK name)
        return FakeTimestamp(NULL)

    def ViewportGeometry(self):  # noqa: N802
        return SimpleNamespace(point_00=None, point_11=None)

    def API(self, name, vg):  # noqa: N802
        self.viewport = vg
        sdk = self

        class Api:
            def wait_for_new_tracking_state_set(self, last, timeout_ms):
                time.sleep(1.0 / sdk.hz)
                return True

            def get_latest_tracking_state_set(self):
                return sdk.state()

            def get_version(self):
                return SimpleNamespace(major=2, minor=3, patch=0, build=1)

        return Api()

    def state(self):
        with self.lock:
            self.n += 1
            n = self.n
        t = time.perf_counter() - self.t0
        tx, ty = self.display.current or (1720.0, 720.0)
        x = tx + self.offset[0] + self.rng.normal(0, self.noise)
        y = ty + self.offset[1] + self.rng.normal(0, self.noise)
        conf = 0 if self.lost_every and n % self.lost_every == 0 else self.conf
        p = SimpleNamespace(x=int(round(x)), y=int(round(y)))
        g = SimpleNamespace(point_of_regard=p, unbounded_point_of_regard=p, confidence=conf)
        us = SimpleNamespace(timestamp_in_seconds=t, unified_screen_gaze=g)
        return SimpleNamespace(user_state=lambda: us)


class TargetDisplay(NullDisplay):
    """NullDisplay that remembers which dot is on screen, as the eyes would."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.current = None
        self.marks = []

    def target(self, x, y, progress, sampling):
        self.current = (x, y)
        self.marks.append(self.rec_mark)


FAST = Timing(settle_s=0.15, sample_s=0.2, start_delay_s=0.05)


def _run(offset_px=(0.0, 0.0), **kw):
    geom = ScreenGeometry()
    display = TargetDisplay()
    sdk = FakeSDK(display, offset_px, **kw)
    api = beam.connect(sdk, (0, 0, geom.width_px, geom.height_px))
    run, res = beam_validate(display, api, sdk, geom, FAST, min_conf=2, start_timeout_s=10)
    return geom, display, sdk, run, res


def test_beam_validate_scores_a_good_tracker():
    geom, display, sdk, run, res = _run()
    assert sdk.viewport.point_11.x == geom.width_px
    assert res["w3"]["pass"] and res["w3"]["centre"]["median_deg"] < 0.5
    assert res["w4"]["pass"]
    assert res["w5"]["pass"] is None and 40 < res["w5"]["beam_hz"] < 70
    assert res["confidence"]["high"] > 0 and len(res["points"]) == 21
    assert set(display.marks) == {"REC Beam"}  # the red mark shows on every dot
    assert display.rec_mark is None  # and goes once recording stops
    # Saved without landmarks, loads back, and scores the same offline.
    again = RunData.load(run.folder)
    assert again.meta["source"] == "beam" and len(again.landmarks) == 0 and len(again.frames) == len(run.frames)
    assert evaluate_beam_run(again, geom)["w3"]["all_median_deg"] == res["w3"]["all_median_deg"]


def test_beam_offset_fails_w3_and_shows_bias():
    geom, _, _, _, res = _run(offset_px=(4 * 38.4, 0.0))  # about 4 deg to the right
    assert not res["w3"]["pass"]
    assert 3.0 < res["w3"]["centre"]["bias_h_deg"] < 5.0


def test_low_confidence_samples_are_not_scored():
    geom, _, _, run, res = _run(lost_every=3)
    lost = sum(1 for f in run.frames if f["conf"] == 0)
    assert lost > 0 and res["confidence"]["lost"] == lost
    assert all("x" not in f for f in run.frames if f["conf"] == 0)
    assert res["w3"]["frames_used"] <= len(run.frames) - lost


def test_esc_keeps_nothing(tmp_path):
    geom = ScreenGeometry()

    class EscDisplay(TargetDisplay):
        def poll(self, wait_ms=1):
            return 27

    display = EscDisplay()
    sdk = FakeSDK(display)
    api = beam.connect(sdk, (0, 0, geom.width_px, geom.height_px))
    from webcamgaze.phase1 import runs_dir
    from webcamgaze.targets import Aborted

    before = set(runs_dir().iterdir())
    with pytest.raises(Aborted):
        beam_validate(display, api, sdk, geom, FAST, start_timeout_s=10)
    assert set(runs_dir().iterdir()) == before


def test_beam_check_reports_samples():
    geom = ScreenGeometry()
    display = TargetDisplay()
    sdk = FakeSDK(display)
    r = beam_check(beam.connect(sdk, (0, 0, geom.width_px, geom.height_px)), sdk, geom, seconds=0.5)
    assert r["samples"] > 10 and r["last_confidence"] == 3 and r["sdk_version"] == "2.3.0.1"


def test_window_offset_maps_into_window_pixels():
    geom = ScreenGeometry()
    sdk = FakeSDK(TargetDisplay())
    loop = beam.BeamLoop(None, sdk, time.perf_counter_ns(), (100, 50, geom.width_px // 2, geom.height_px // 2), (geom.width_px, geom.height_px))
    p = SimpleNamespace(x=100 + 10, y=50 + 20)
    us = SimpleNamespace(timestamp_in_seconds=1.0, unified_screen_gaze=SimpleNamespace(point_of_regard=p, unbounded_point_of_regard=p, confidence=2))
    rec = loop.sample(SimpleNamespace(user_state=lambda: us))
    assert rec.gaze == pytest.approx((20.0, 40.0), abs=0.2) and rec.face


def test_helpers_accept_binding_shapes():
    assert beam.ts_value(FakeTimestamp(2.5)) == 2.5 and beam.ts_value(1.25) == 1.25 and math.isnan(beam.ts_value("x"))

    class Enum:
        def __init__(self, name):
            self.name = name

        def __int__(self):
            raise TypeError

    assert beam.confidence_level(2) == 2
    assert beam.confidence_level(Enum("TrackingConfidence.HIGH")) == 3
    assert beam.confidence_level(Enum("LOST_TRACKING")) == 0


def test_missing_sdk_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "eyeware", None)
    with pytest.raises(RuntimeError, match="pip install beam-eye-tracker"):
        beam.load_sdk()


def test_cli_beam_score_and_summary(tmp_path):
    geom, _, _, run, res = _run()
    out = tmp_path / "score.json"
    assert main(["beam-score", str(run.folder), str(run.folder), "--out", str(out)]) == 0
    import json

    doc = json.loads(out.read_text())
    assert doc["validations"][0]["w3"]["all_median_deg"] == res["w3"]["all_median_deg"]
    assert doc["w6"]["growth_deg"] == 0.0
    sy = {"webcamgaze": "0", "os": "x", "python": "3"}
    text = compact_beam({"system": sy, "setup": "s", "beam_sdk": "2.3.0.1", "validation": res, "w6": doc["w6"]})
    assert "W3 PASS" in text and "W5 not measured" in text and "W6" in text


def test_beam_parser():
    a = build_parser().parse_args(["beam", "--check", "--min-confidence", "high", "--drift-minutes", "0"])
    assert a.check and a.min_confidence == "high" and a.drift_minutes == 0
