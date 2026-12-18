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
    # Fixation hold (FixationHold): while the gaze stays within fixation_deg of
    # where it rests, the point moves only slowly toward it; two frames in a row
    # outside move it at once. 0 turns it off. 2.0 and 0.05 from Ron's saved
    # checks of 2026-12-17: fixation jitter 25 to 40% lower, accuracy within
    # 0.1 degree, gaze reaching a new dot up to 0.07 s later (a camera with 6 to 8
    # degrees of jitter lost about 0.6 degree of accuracy).
    fixation_deg: float = 2.0
    fixation_follow: float = 0.05  # share of the way the point moves toward each new frame while held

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
        self.fix = FixationHold(self.p.fixation_deg, self.p.fixation_follow) if self.p.fixation_deg > 0 else None
        self.reset()

    def reset(self) -> None:
        self._x: tuple[float, float] | None = None
        self._speed = 0.0
        self._t: float | None = None
        if self.fix is not None:
            self.fix.reset()

    def __call__(self, h: float, v: float, t_s: float) -> tuple[float, float]:
        if self._x is None or self._t is None or t_s <= self._t:
            self._x, self._t, self._speed = (h, v), t_s, 0.0
            return self._hold(h, v)
        dt = t_s - self._t
        self._t = t_s
        speed = math.hypot(h - self._x[0], v - self._x[1]) / dt
        self._speed += _alpha(self.p.d_cutoff_hz, dt) * (speed - self._speed)
        a = _alpha(self.p.min_cutoff_hz + self.p.beta * self._speed, dt)
        self._x = (self._x[0] + a * (h - self._x[0]), self._x[1] + a * (v - self._x[1]))
        return self._hold(*self._x)

    def _hold(self, h: float, v: float) -> tuple[float, float]:
        return (h, v) if self.fix is None else self.fix(h, v)


class FixationHold:  # written for this project, after GazePointer's steady live point
    """Holds the point still while the eyes rest, and lets it jump when they move.

    Each frame within ``radius_deg`` of the held point moves it ``follow`` of the
    way toward that frame, so the tracker's noise barely shows and a slow drift is
    still followed. ``n_break`` frames in a row outside the radius are a new
    fixation: the point jumps to the latest frame, and for the next ``settle``
    frames follows faster (``settle_follow``), because the jump lands while the
    eyes, and the smoothing before this, are still arriving. A single stray frame
    is ignored.
    """

    def __init__(self, radius_deg: float = 2.0, follow: float = 0.05, n_break: int = 2, settle: int = 8,
                 settle_follow: float = 0.35) -> None:  # fmt: skip
        self.radius = radius_deg
        self.follow = follow
        self.n_break = n_break
        self.settle = settle
        self.settle_follow = settle_follow
        self.reset()

    def reset(self) -> None:
        self._c: tuple[float, float] | None = None
        self._out = 0
        self._since = 0  # frames since the last jump

    def __call__(self, h: float, v: float) -> tuple[float, float]:
        c = self._c
        if c is None:
            self._c = (h, v)
        elif math.hypot(h - c[0], v - c[1]) <= self.radius:
            self._out = 0
            self._since += 1
            k = self.settle_follow if self._since <= self.settle else self.follow
            self._c = (c[0] + k * (h - c[0]), c[1] + k * (v - c[1]))
        else:
            self._out += 1
            if self._out >= self.n_break:
                self._c, self._out, self._since = (h, v), 0, 0
        assert self._c is not None
        return self._c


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
