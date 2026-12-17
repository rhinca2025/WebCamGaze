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
    def __init__(self, keep: float = 0.7, gate_deg: float = 5.0, regime_clicks: int = 3, agree_deg: float = 3.0,
                 max_deg: float = 15.0) -> None:  # fmt: skip
        self.keep, self.gate_deg, self.regime_clicks, self.agree_deg, self.max_deg = keep, gate_deg, regime_clicks, agree_deg, max_deg
        self.offset = np.zeros(2)
        self.accepted = 0
        self.ignored = 0
        self._rejected: list[np.ndarray] = []

    def update(self, residual) -> bool:
        """Learn from one click: gaze minus click, in degrees. True when it was used."""
        r = np.asarray(residual, dtype=np.float64)
        if not np.all(np.isfinite(r)) or math.hypot(*r) > self.max_deg:
            self.ignored += 1
            return False
        if self.accepted == 0:
            self.offset = r.copy()
        elif math.hypot(*(r - self.offset)) > self.gate_deg:
            self._rejected.append(r)
            self._rejected = self._rejected[-self.regime_clicks :]
            if len(self._rejected) == self.regime_clicks:
                m = np.mean(self._rejected, axis=0)
                if all(math.hypot(*(x - m)) <= self.agree_deg for x in self._rejected):
                    self.offset = m
                    self.accepted += 1
                    self._rejected = []
                    return True
            self.ignored += 1
            return False
        else:
            self.offset = self.keep * self.offset + (1 - self.keep) * r
        self._rejected = []
        self.accepted += 1
        return True

    def apply(self, h: float, v: float) -> tuple[float, float]:
        return h - float(self.offset[0]), v - float(self.offset[1])

    def to_dict(self) -> dict:
        return {"offset_deg": [round(float(x), 3) for x in self.offset], "accepted": self.accepted, "ignored": self.ignored,
                "keep": self.keep, "gate_deg": self.gate_deg}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> "ClickOffset":
        c = cls(keep=d.get("keep", 0.7), gate_deg=d.get("gate_deg", 5.0))
        c.offset = np.asarray(d.get("offset_deg", [0.0, 0.0]), dtype=np.float64)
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
            used = self.offset.update(gaze - target)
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

