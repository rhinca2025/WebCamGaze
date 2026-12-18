"""Beam Eye Tracker (by Eyeware) as a gaze source, behind the same scoring as the webcam.

Beam is separate software that the user installs, signs in to and calibrates
themselves. Its SDK is proprietary and is NOT part of this project: install it
yourself from Eyeware after accepting its licence (``pip install
beam-eye-tracker`` in this project's virtual environment, or the SDK download).
This module imports it only when a Beam command runs.

Beam is not a medical device and must not be used as one.

What we read: ``UserState.unified_screen_gaze``, the point on the Windows
virtual desktop that Beam thinks you are looking at, with its confidence. We map
it into our full-screen window and score it with the same dots, windows and
gates (W3, W4, W6) as the webcam runs. W5 cannot be measured the same way: Beam
stamps samples on its own clock and does not say when the camera frame behind a
sample was taken, so we report Beam's update rate and how fast the gaze point
reaches a new dot instead.

Recording: a Beam run saves gaze samples (no images) in the local data folder,
only after you press Space on a screen that says what is recorded, and shows a
red dot while it records. Nothing is sent anywhere.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

INSTALL_HINT = (
    "Beam's SDK is not installed in this environment. Install the Beam Eye Tracker app from Eyeware, "
    "accept the SDK licence, then run `pip install beam-eye-tracker` in this project's virtual environment."
)

# TrackingConfidence: LOST_TRACKING 0, LOW 1, MEDIUM 2, HIGH 3
CONFIDENCE = {"lost": 0, "low": 1, "medium": 2, "high": 3}


def load_sdk() -> Any:
    try:
        from eyeware import beam_eye_tracker as bet  # proprietary, installed by the user
    except ImportError as e:
        raise RuntimeError(INSTALL_HINT) from e
    return bet


def ts_value(t: Any) -> float:
    """A Beam timestamp as float seconds, whether the binding hands back a Timestamp or a float."""
    v = getattr(t, "value", t)
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def confidence_level(c: Any) -> int:
    for get in (lambda: int(c), lambda: int(c.value)):
        try:
            return get()
        except (TypeError, ValueError, AttributeError):
            pass
    name = str(getattr(c, "name", c)).rsplit(".", 1)[-1].upper()
    return {"LOST_TRACKING": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}.get(name, 0)


def connect(sdk: Any, rect: tuple[int, int, int, int], name: str = "WebCamGaze") -> Any:
    """Create the API object, with our full-screen window as Beam's viewport."""
    x, y, w, h = rect
    p00, p11 = sdk.Point(int(x), int(y)), sdk.Point(int(x + w), int(y + h))
    try:  # Eyeware's samples build it empty and set the points; the reference also lists (point_00, point_11)
        vg = sdk.ViewportGeometry()
        vg.point_00, vg.point_11 = p00, p11
    except TypeError:
        vg = sdk.ViewportGeometry(p00, p11)
    try:
        return sdk.API(name, vg)
    except RuntimeError as e:
        raise RuntimeError(f"Could not connect to Beam ({e}). Is the Beam Eye Tracker app installed, open and tracking?") from e


def sdk_version(api: Any) -> str | None:
    try:
        v = api.get_version()
        return f"{v.major}.{v.minor}.{v.patch}.{v.build}"
    except Exception:
        return None


@dataclass
class BeamRec:
    """One Beam sample, on our run clock. Shaped like run.FrameRec where the UI looks."""

    idx: int
    t_ms: float  # when we received it, ms since run start
    beam_s: float  # Beam's own timestamp, seconds since its tracking started
    conf: int
    gaze: tuple[float, float] | None  # window pixels, from the unbounded point of regard
    bounded: tuple[float, float] | None  # window pixels, Beam's point clamped to the screens
    face: bool = False  # confidence at or above the run's minimum
    blink: bool = False

    def to_dict(self) -> dict:
        d = {"idx": self.idx, "t_ms": round(self.t_ms, 3), "beam_s": round(self.beam_s, 6), "conf": self.conf, "face": self.face}
        if self.gaze is not None:
            d["x"], d["y"] = round(self.gaze[0], 2), round(self.gaze[1], 2)
        if self.bounded is not None:
            d["bx"], d["by"] = round(self.bounded[0], 2), round(self.bounded[1], 2)
        return d


class BeamLoop(threading.Thread):
    """Receives every new Beam sample and keeps it while recording.

    Has the attributes show_targets, wait_for_start and make_run look at
    (recording, latest, error, frames, raw, size), so the same screens run on it.
    """

    def __init__(self, api: Any, sdk: Any, t0_ns: int, rect: tuple[int, int, int, int], size_px: tuple[int, int], min_conf: int = 2) -> None:
        super().__init__(name="beam", daemon=True)
        self.api, self.sdk, self.t0_ns, self.min_conf = api, sdk, t0_ns, min_conf
        rx, ry, rw, rh = rect
        self._origin = (rx, ry)
        self._scale = (size_px[0] / rw if rw else 1.0, size_px[1] / rh if rh else 1.0)
        self.frames: list[BeamRec] = []
        self.raw = bytearray()  # no landmarks from Beam
        self.size: tuple[int, int] | None = None
        self.latest: BeamRec | None = None
        self.error: str | None = None
        self.received = 0
        self.recording = threading.Event()
        self._halt = threading.Event()
        self._lock = threading.Lock()

    def _to_window(self, p: Any) -> tuple[float, float]:
        return ((p.x - self._origin[0]) * self._scale[0], (p.y - self._origin[1]) * self._scale[1])

    def sample(self, state_set: Any) -> BeamRec | None:
        us = state_set.user_state()
        t = ts_value(us.timestamp_in_seconds)
        null = ts_value(self.sdk.NULL_DATA_TIMESTAMP())
        if not math.isfinite(t) or t == null:
            return None
        g = us.unified_screen_gaze
        conf = confidence_level(g.confidence)
        gaze = bounded = None
        if conf > 0:
            gaze = self._to_window(getattr(g, "unbounded_point_of_regard", g.point_of_regard))
            bounded = self._to_window(g.point_of_regard)
        return BeamRec(-1, (time.perf_counter_ns() - self.t0_ns) / 1e6, t, conf, gaze, bounded, face=conf >= self.min_conf)

    def run(self) -> None:
        last = self.sdk.NULL_DATA_TIMESTAMP()  # the binding may update this in place
        last_t = math.nan
        try:
            while not self._halt.is_set():
                if not self.api.wait_for_new_tracking_state_set(last, 50):
                    continue
                rec = self.sample(self.api.get_latest_tracking_state_set())
                if rec is None or rec.beam_s == last_t:
                    time.sleep(0.002)  # nothing new (or tracking is off): don't spin
                    continue
                last_t = rec.beam_s
                self.received += 1
                with self._lock:
                    self.latest = rec
                    if self.recording.is_set():
                        rec.idx = len(self.frames)
                        self.frames.append(rec)
                        self.size = (0, 0)
        except Exception as e:  # surface failures to the UI thread
            self.error = f"{type(e).__name__}: {e}"

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=3)


def frame_gaze(frames: list[dict], geom, min_conf: int) -> tuple[np.ndarray, np.ndarray]:
    """(h, v) degrees per saved Beam sample and a mask of samples at or above min_conf."""
    hv = np.full((len(frames), 2), np.nan)
    ok = np.zeros(len(frames), dtype=bool)
    for i, f in enumerate(frames):
        if "x" in f and f.get("conf", 0) >= min_conf:
            hv[i] = geom.to_deg(f["x"], f["y"])
            ok[i] = True
    return hv, ok
