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
    assert names == ["camera 1 alone", "camera 0 alone", "both together", "both + face tracking", "both + tracking + full-screen window"]
    for s in r["steps"]:
        assert "error" not in s, s
        assert all(f > 15 for f in s["fps"])
    assert r["steps"][3]["tracker_ms_p50"][0] >= 2
    assert r["verdict"].startswith("No step")


def test_verdicts_name_the_bottleneck():
    alone = [{"step": "camera 1 alone", "cameras": [1], "fps": [30.0]}, {"step": "camera 0 alone", "cameras": [0], "fps": [30.0]}]
    usb = alone + [{"step": "both together", "cameras": [1, 0], "fps": [15.0, 29.0]}]
    assert "USB" in verdict(usb, 2)
    cpu = alone + [{"step": "both together", "cameras": [1, 0], "fps": [30.0, 29.0]},
                   {"step": "both + face tracking", "cameras": [1, 0], "fps": [12.0, 20.0]}]  # fmt: skip
    assert "processor" in verdict(cpu, 2)
    win = cpu[:3] + [{"step": "both + face tracking", "cameras": [1, 0], "fps": [29.0, 29.0]},
                     {"step": "both + tracking + full-screen window", "cameras": [1, 0], "fps": [9.0, 14.0]}]  # fmt: skip
    assert "drawing" in verdict(win, 2)
    assert build_parser().parse_args(["capture-test", "--camera", "1", "--camera2", "0"]).seconds == 8.0
