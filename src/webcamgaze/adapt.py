"""Correct gaze from the user's own clicks, so it follows small changes by itself.

Your two-camera runs on 2026-12-17 showed that what moves over 15 minutes is
mostly a fixed offset (the eye-mesh model was 7.4 deg low on both cameras
after 15 minutes, with head and light unchanged). People look at what they
click, so each mouse click is a free calibration point: the gaze just before
the click, minus where the click landed, is the current offset.

ClickOffset keeps a running estimate of that offset and takes it off every
gaze point:

* each accepted click moves the estimate part of the way (``keep`` is how much
  of the old estimate stays);
* a click far from the current estimate (more than ``gate_deg``) is treated as
  a click made without looking, and ignored;
* but if ``regime_clicks`` ignored clicks in a row agree with each other within
  ``agree_deg``, the setup really changed (a new seat, new light), and the
  estimate jumps to them.

Nothing here needs dots or a recalibration. The offset is saved beside the
calibration so the next session starts from it.
"""

from __future__ import annotations

import collections
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

from webcamgaze.screen import ScreenGeometry


class ClickOffset:
    """Running correction from clicks: per axis, corrected = gain * gaze + shift (degrees).

    With clicks in one area it acts as an offset. Clicks spread across the screen
    also teach the gain, which an offset cannot fix: Ron's live test on
    2026-12-17 read +5 deg on the right of the screen and -7.6 on the left, the
    pattern of sitting closer than at calibration. The gain is pulled toward 1
    (``gain_prior``, in deg^2, about one click 17 deg from centre) and kept within
    ``gain_limits``. Recent clicks count most (``keep`` per click).
    """

    def __init__(self, keep: float = 0.85, gate_deg: float = 8.0, regime_clicks: int = 3, agree_deg: float = 3.0,
                 max_deg: float = 20.0, history: int = 30, gate_per_deg: float = 0.25, gain_prior: float = 300.0,
                 gain_limits: tuple[float, float] = (0.6, 1.6)) -> None:  # fmt: skip
        self.keep, self.gate_deg, self.regime_clicks, self.agree_deg, self.max_deg = keep, gate_deg, regime_clicks, agree_deg, max_deg
        self.history, self.gain_prior, self.gain_limits, self.gate_per_deg = history, gain_prior, gain_limits, gate_per_deg
        self.gain = np.ones(2)
        self.shift = np.zeros(2)
        self.points: list[tuple[np.ndarray, np.ndarray]] = []  # (gaze, target) of accepted clicks, oldest first
        self.accepted = 0
        self.ignored = 0
        self._rejected: list[tuple[np.ndarray, np.ndarray]] = []

    @property
    def offset(self) -> np.ndarray:
        """What is taken off a gaze point at the screen centre (gaze minus corrected), for display."""
        return -self.shift

    def _refit(self) -> None:
        g = np.array([p[0] for p in self.points])
        t = np.array([p[1] for p in self.points])
        w = self.keep ** np.arange(len(g) - 1, -1, -1)
        for ax in range(2):
            x, y = g[:, ax], t[:, ax]
            # Weighted least squares for (a, c) with a ridge pulling a toward 1.
            A = np.array([[np.sum(w * x * x) + self.gain_prior, np.sum(w * x)], [np.sum(w * x), np.sum(w) + 1e-6]])
            b = np.array([np.sum(w * x * y) + self.gain_prior, np.sum(w * y)])
            a, c = np.linalg.solve(A, b)
            a = float(np.clip(a, *self.gain_limits))
            c = float(np.sum(w * (y - a * x)) / np.sum(w))  # best shift for the clipped gain
            self.gain[ax], self.shift[ax] = a, c

    def update(self, gaze, target) -> bool:
        """Learn from one click: the gaze before it and where it landed, in degrees. True when used."""
        g, t = np.asarray(gaze, dtype=np.float64), np.asarray(target, dtype=np.float64)
        r = self.gain * g + self.shift - t
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(t))) or math.hypot(*(g - t)) > self.max_deg + 10 * (self.accepted == 0):
            self.ignored += 1
            return False
        # A wrong scale errs in proportion to how far out you look, so the gate widens there.
        if self.accepted and math.hypot(*r) > self.gate_deg + self.gate_per_deg * math.hypot(*g):
            self._rejected = (self._rejected + [(g, t)])[-self.regime_clicks :]
            res = [self.gain * a + self.shift - b for a, b in self._rejected]
            if len(res) == self.regime_clicks and all(math.hypot(*(x - np.mean(res, axis=0))) <= self.agree_deg for x in res):
                self.points = list(self._rejected)  # the setup changed: start again from these
                self._rejected = []
                self.gain[:] = 1.0
                self._refit()
                self.accepted += 1
                return True
            self.ignored += 1
            return False
        self._rejected = []
        self.points = (self.points + [(g, t)])[-self.history :]
        self._refit()
        self.accepted += 1
        return True

    def apply(self, h: float, v: float) -> tuple[float, float]:
        return float(self.gain[0] * h + self.shift[0]), float(self.gain[1] * v + self.shift[1])

    def to_dict(self) -> dict:
        return {"gain": [round(float(x), 4) for x in self.gain], "shift_deg": [round(float(x), 3) for x in self.shift],
                "offset_deg": [round(float(x), 3) for x in self.offset], "accepted": self.accepted, "ignored": self.ignored,
                "points": [[[round(float(v), 3) for v in a], [round(float(v), 3) for v in b]] for a, b in self.points]}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> "ClickOffset":
        c = cls()
        if "gain" in d:
            c.gain = np.asarray(d["gain"], dtype=np.float64)
            c.shift = np.asarray(d.get("shift_deg", [0.0, 0.0]), dtype=np.float64)
        else:  # 0.2.12 files hold an offset only
            c.shift = -np.asarray(d.get("offset_deg", [0.0, 0.0]), dtype=np.float64)
        c.points = [(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)) for a, b in d.get("points", [])]
        c.accepted = int(d.get("accepted", 0))
        c.ignored = int(d.get("ignored", 0))
        return c


class ClickAdapter:
    """Live click correction for an estimator: it sees the gaze before correction and every click.

    The estimator calls ``observe`` with each uncorrected (h, v) and ``apply`` to
    correct it. Clicks come from ``click`` (screen pixels), from any thread.
    The gaze for a click is the median over ``before_s`` to ``after_s`` around it.
    """

    def __init__(self, geom: ScreenGeometry, offset: ClickOffset | None = None, before_s: float = 0.4, after_s: float = 0.0,
                 history_s: float = 2.0, min_samples: int = 3) -> None:  # fmt: skip
        self.geom = geom
        self.offset = offset or ClickOffset()
        self.before_s, self.after_s, self.history_s, self.min_samples = before_s, after_s, history_s, min_samples
        self._hist: collections.deque = collections.deque()
        self._lock = threading.Lock()
        self.clicks: list[dict] = []

    def observe(self, h: float, v: float, t: float | None = None) -> None:
        t = time.perf_counter() if t is None else t
        with self._lock:
            self._hist.append((t, h, v))
            while self._hist and self._hist[0][0] < t - self.history_s:
                self._hist.popleft()

    def apply(self, h: float, v: float) -> tuple[float, float]:
        with self._lock:
            return self.offset.apply(h, v)

    def click(self, x: float, y: float, t: float | None = None) -> bool:
        """One click at screen pixel (x, y). True when it changed the correction."""
        t = time.perf_counter() if t is None else t
        with self._lock:
            pts = [(h, v) for (ts, h, v) in self._hist if t - self.before_s <= ts <= t + self.after_s]
            if len(pts) < self.min_samples:
                return False
            gaze = np.median(np.asarray(pts), axis=0)
            target = np.asarray(self.geom.to_deg(x, y))
            used = self.offset.update(gaze, target)
            self.clicks.append({"t": round(t, 3), "x": round(x, 1), "y": round(y, 1), "residual_deg": [round(float(a), 2) for a in gaze - target],
                                "used": used})  # fmt: skip
            return used

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.offset.to_dict(), indent=2))

    @staticmethod
    def load_offset(path: Path) -> ClickOffset | None:
        try:
            return ClickOffset.from_dict(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            return None


class GlobalClicks(threading.Thread):
    """Left clicks anywhere on the screen, on Windows, without hooks or extra packages.

    Polls the left button and the cursor position ``hz`` times a second and
    calls ``on_click(x, y, t)`` (physical pixels, perf_counter seconds) on each
    press. Needs the process to be DPI aware (screen.enable_dpi_awareness) so the
    cursor is in physical pixels. ``available()`` is False elsewhere.
    """

    VK_LBUTTON = 0x01

    def __init__(self, on_click, hz: float = 100.0) -> None:
        super().__init__(name="clicks", daemon=True)
        self.on_click, self.period = on_click, 1.0 / hz
        self._halt = threading.Event()

    @staticmethod
    def available() -> bool:
        return sys.platform == "win32"

    def run(self) -> None:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        pt = wintypes.POINT()
        down = False
        while not self._halt.is_set():
            now = bool(user32.GetAsyncKeyState(self.VK_LBUTTON) & 0x8000)
            if now and not down and user32.GetCursorPos(ctypes.byref(pt)):
                try:
                    self.on_click(float(pt.x), float(pt.y), time.perf_counter())
                except Exception:  # a bad click must not stop the poller
                    pass
            down = now
            self._halt.wait(self.period)

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=1)

