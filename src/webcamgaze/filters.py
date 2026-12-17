"""One Euro filter (Casiez, Roussel and Vogel, CHI 2012), written from the paper.

A first-order low-pass filter whose cutoff rises with the signal's speed: slow
movement (a fixation's jitter) is smoothed hard, fast movement (a saccade) passes
almost unfiltered. Here it runs on gaze angles in degrees, so beta is per
degree-per-second of speed and the defaults do not depend on screen size.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


@dataclass
class OneEuroParams:
    # 0.3 and 0.01 from Ron's lit 1080p run of 2026-12-17: fixation jitter about a
    # third lower than 0.8 and 0.04, accuracy the same, gaze reaching a new dot
    # about 0.1 s later.
    min_cutoff_hz: float = 0.3  # smoothing during fixation; lower is smoother but laggier
    beta: float = 0.01  # how fast the cutoff rises with speed (per deg/s)
    d_cutoff_hz: float = 1.0  # smoothing of the speed estimate itself

    def to_dict(self) -> dict:
        return asdict(self)


class OneEuro1D:
    def __init__(self, p: OneEuroParams) -> None:
        self.p = p
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._t: float | None = None

    def __call__(self, x: float, t_s: float) -> float:
        if self._x is None or self._t is None or t_s <= self._t:
            self._x, self._t, self._dx = x, t_s, 0.0
            return x
        dt = t_s - self._t
        self._t = t_s
        dx = (x - self._x) / dt
        self._dx += _alpha(self.p.d_cutoff_hz, dt) * (dx - self._dx)
        cutoff = self.p.min_cutoff_hz + self.p.beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        return self._x


class OneEuro2D:
    """Filters (h, v) together: both axes share the 2D speed, so a saccade along
    one axis does not leave the other lagging behind."""

    def __init__(self, p: OneEuroParams | None = None) -> None:
        self.p = p or OneEuroParams()
        self.reset()

    def reset(self) -> None:
        self._x: tuple[float, float] | None = None
        self._speed = 0.0
        self._t: float | None = None

    def __call__(self, h: float, v: float, t_s: float) -> tuple[float, float]:
        if self._x is None or self._t is None or t_s <= self._t:
            self._x, self._t, self._speed = (h, v), t_s, 0.0
            return h, v
        dt = t_s - self._t
        self._t = t_s
        speed = math.hypot(h - self._x[0], v - self._x[1]) / dt
        self._speed += _alpha(self.p.d_cutoff_hz, dt) * (speed - self._speed)
        a = _alpha(self.p.min_cutoff_hz + self.p.beta * self._speed, dt)
        self._x = (self._x[0] + a * (h - self._x[0]), self._x[1] + a * (v - self._x[1]))
        return self._x


BLINK_HOLD_S = 0.15


class BlinkHold:
    """Holds the gaze point through a blink and for ``hold_s`` after it.

    The frames just after a blink, with the lids still opening, read as looking
    10 to 30 degrees off; blink detection lets them through. Holding the last
    point a little longer keeps them out without delaying any other frame.
    """

    def __init__(self, hold_s: float = BLINK_HOLD_S) -> None:
        self.hold_s = hold_s
        self.until = -math.inf

    def __call__(self, blink: bool, t_s: float) -> bool:
        """True when this frame's estimate should be held back."""
        if blink:
            self.until = t_s + self.hold_s
            return True
        return t_s < self.until

    def reset(self) -> None:
        self.until = -math.inf
