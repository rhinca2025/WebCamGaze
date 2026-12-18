"""The capture test's steps and verdicts, with simulated cameras."""

import time

import numpy as np
from conftest import FakeCamera

from webcamgaze.camera import CameraConfig
from webcamgaze.captest import capture_test, verdict
from webcamgaze.cli import build_parser
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import NullDisplay


class SlowTracker:
    def process(self, img, t_ms):
        time.sleep(0.002)

    def close(self):
        pass


def test_capture_test_runs_every_step():
    frames = [np.zeros((48, 64, 3), np.uint8)] * 10
    geom = ScreenGeometry()

    def display():
        d = NullDisplay()
        d.w, d.h = geom.width_px, geom.height_px
        return d

    r = capture_test([CameraConfig(index=1), CameraConfig(index=0)], seconds=0.6, warmup=0.2, display_factory=display,
                     make_camera=lambda cfg: FakeCamera(frames, fps=30), make_tracker=SlowTracker)  # fmt: skip
    names = [s["step"] for s in r["steps"]]
    assert names == ["camera 1 alone", "camera 0 alone", "both together", "both + face tracking", "both + tracking + still window",
                     "both + tracking + calibration dots"]
    for s in r["steps"]:
        assert "error" not in s, s
        assert all(f > 15 for f in s["fps"])
    assert r["steps"][3]["tracker_ms_p50"][0] >= 2
    assert r["verdict"].startswith("No step")


def test_verdicts_name_each_loss_worst_first():
    alone = [{"step": "camera 1 alone", "cameras": [1], "fps": [30.0]}, {"step": "camera 0 alone", "cameras": [0], "fps": [30.1]}]
    usb = alone + [{"step": "both together", "cameras": [1, 0], "fps": [15.0, 29.0]}]
    assert "USB" in verdict(usb, 2)
    cpu = alone + [{"step": "both together", "cameras": [1, 0], "fps": [30.0, 29.0]},
                   {"step": "both + face tracking", "cameras": [1, 0], "fps": [12.0, 20.0]}]  # fmt: skip
    assert "processor" in verdict(cpu, 2)
    # Ron's result on 2026-12-17: both lost frames together, and far more with the window.
    ron = alone + [{"step": "both together", "cameras": [1, 0], "fps": [14.8, 19.4]},
                   {"step": "both + face tracking", "cameras": [1, 0], "fps": [14.9, 19.7]},
                   {"step": "both + tracking + full-screen window", "cameras": [1, 0], "fps": [2.1, 3.7]}]  # fmt: skip
    v = verdict(ron, 2)
    assert v.startswith("The full-screen window costs 86%") and "USB" in v and "processor" not in v
    dots = alone[:1] + [{"step": "camera 1 + face tracking", "cameras": [1], "fps": [29.0]},
                        {"step": "camera 1 + tracking + still window", "cameras": [1], "fps": [28.0]},
                        {"step": "camera 1 + tracking + calibration dots", "cameras": [1], "fps": [14.0]}]  # fmt: skip
    assert verdict(dots, 1).startswith("Redrawing the dots costs 50%")
    assert verdict(alone + [{"step": "both together", "cameras": [1, 0], "fps": [29.0, 29.0]}], 2).startswith("No step")
    assert build_parser().parse_args(["capture-test", "--camera", "1", "--camera2", "0"]).seconds == 8.0


def test_dot_is_redrawn_only_when_it_changes(monkeypatch):
    from webcamgaze import targets

    shown = []
    d = targets.OpenCvDisplay(ScreenGeometry())

    class CV:
        LINE_AA = 16

        def circle(self, *a, **k):
            pass

        def imshow(self, name, img):
            shown.append(1)

    d._cv2 = CV()
    t = [0.0]
    monkeypatch.setattr(targets.time, "perf_counter", lambda: t[0])
    for i in range(100):  # 1 s of shrinking ring at 100 calls a second, then 1 s still
        t[0] = i / 100
        d.target(500, 500, i / 100, False)
    ring = len(shown)
    for i in range(100):
        t[0] = 1 + i / 100
        d.target(500, 500, 1.0, True)
    assert 14 <= ring <= 17 and len(shown) == ring + 1
    d.target(900, 500, 0.0, False)  # a new dot shows at once
    assert len(shown) == ring + 2


def test_a_camera_slow_on_its_own_is_named():
    # Ron's DirectShow run on 2026-12-17: camera 0 fell back to YUY2 at 1 fps.
    alone = [{"step": "camera 1 alone", "cameras": [1], "fps": [30.0]}, {"step": "camera 0 alone", "cameras": [0], "fps": [1.0]}]
    rest = [{"step": "both together", "cameras": [1, 0], "fps": [29.9, 1.0]}]
    v = verdict(alone + rest, 2, want_fps={1: 30, 0: 30})
    assert v.startswith("Camera 0 gives only 1 fps on its own, not 30") and "No step" not in v


def test_second_camera_can_use_its_own_backend():
    from webcamgaze.cli import _cfg2

    a = build_parser().parse_args(["capture-test", "--camera", "1", "--camera2", "0", "--backend", "dshow", "--backend2", "msmf"])
    assert a.backend == "dshow" and _cfg2(a).backend == "msmf"
    a = build_parser().parse_args(["capture-test", "--camera", "1", "--camera2", "0", "--backend", "dshow"])
    assert _cfg2(a).backend == "dshow"
    a = build_parser().parse_args(["capture-test", "--camera", "1"])
    assert _cfg2(a, {"index": 0, "width": 1920, "height": 1080, "backend": "msmf"}).backend == "msmf"
