"""Target grids and the full-screen window that shows them.

The window is plain OpenCV (Apache-2.0), so Phase 1 adds no GUI dependency.
Drawing runs on the main thread; tracking runs on its own thread (see run.py).
Even so, redrawing the 3440x1440 canvas many times a second cost camera frames
on Ron's PC, so a dot is redrawn only when it changes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from webcamgaze.screen import ScreenGeometry

# Plan: 7 by 4 calibration grid at these fractions, so the fit never extrapolates
# to an edge, and a separate 7 by 3 grid for validation.
CALIB_COLS = (0.03, 0.19, 0.35, 0.50, 0.65, 0.81, 0.97)
CALIB_ROWS = (0.05, 0.35, 0.65, 0.95)
VALID_COLS = (0.10, 0.24, 0.37, 0.50, 0.63, 0.76, 0.90)
VALID_ROWS = (0.20, 0.50, 0.80)

# Head-move rounds: 9 dots each, shown with the head held turned or tilted, so
# the fit sees head pose change while gaze stays put. Without them the head
# follows the eyes during calibration and the model learns head pose as a
# stand-in for gaze, which breaks when posture shifts by a degree.
HEAD_MOVE_COLS = (0.19, 0.50, 0.81)
HEAD_MOVE_ROWS = (0.20, 0.50, 0.80)
HEAD_MOVES = (
    ("left", "Turn your head a little to the LEFT, so your nose points at the left third of the screen."),
    ("right", "Turn your head a little to the RIGHT, so your nose points at the right third of the screen."),
    ("up", "Tilt your chin UP a little, so your nose points at the top edge of the screen."),
    ("down", "Tilt your chin DOWN a little, so your nose points at the bottom edge of the screen."),
)


@dataclass(frozen=True)
class Target:
    i: int
    x: float
    y: float


def grid(geom: ScreenGeometry, cols, rows, seed: int | None = 7, first: int = 0) -> list[Target]:
    """Grid targets in a shuffled but repeatable order (fixed seed).

    A shuffle avoids an order the eyes can anticipate; the fixed seed keeps runs
    comparable with each other.
    """
    pts = [(c * geom.width_px, r * geom.height_px) for r in rows for c in cols]
    order = list(range(len(pts)))
    if seed is not None:
        np.random.default_rng(seed).shuffle(order)
    return [Target(first + k, *pts[j]) for k, j in enumerate(order)]


def calibration_targets(geom: ScreenGeometry) -> list[Target]:
    return grid(geom, CALIB_COLS, CALIB_ROWS)


def head_move_targets(geom: ScreenGeometry, round_no: int, first: int = 0) -> list[Target]:
    """The 9 dots of one head-move round, in a different repeatable order per round."""
    return grid(geom, HEAD_MOVE_COLS, HEAD_MOVE_ROWS, seed=100 + round_no, first=first)


def validation_targets(geom: ScreenGeometry) -> list[Target]:
    return grid(geom, VALID_COLS, VALID_ROWS, seed=11)


# Gliding calibration. The dot glides from stop to stop and rests at each one,
# so the fit sees the eyes in motion as well as at rest, and each phase sits on
# its own screen brightness, so it sees the pupils and the face lit as they will
# be when the screen shows a dark or a light window. The idea comes from watching
# GazePointer calibrate (a video Ron recorded, 2026-12-17); no code of it is used.
GLIDE_COLS = (0.03, 0.35, 0.65, 0.97)
GLIDE_ROWS = (0.05, 0.35, 0.65, 0.95)
GREY, LIGHT, DARK, BLACK = 110, 235, 45, 12


@dataclass(frozen=True)
class GlidePhase:
    name: str  # what the run records under "phase"
    background: int  # screen grey level, 0-255
    targets: tuple[Target, ...]  # the stops, in the order the dot visits them
    head: str = "natural"  # head-move round, or "natural"
    prompt: tuple[str, ...] = ()  # instructions shown first; empty means the phase starts by itself


def serpentine(geom: ScreenGeometry, cols, rows, first: int = 0) -> list[Target]:
    """Row by row, left to right then right to left, so each glide is to a neighbour."""
    out = []
    for r_no, r in enumerate(rows):
        row = cols if r_no % 2 == 0 else tuple(reversed(cols))
        out += [Target(first + len(out) + k, c * geom.width_px, r * geom.height_px) for k, c in enumerate(row)]
    return out


def glide_plan(geom: ScreenGeometry, head_moves: bool = True) -> list[GlidePhase]:
    """The phases of a gliding calibration.

    First a 4 by 4 grid on mid grey with the head free. With ``head_moves`` the
    four head-move rounds follow, 9 stops each, each on another brightness (light,
    dark, near black, grey). Without them, two 3 by 3 rounds on light and dark.
    """
    phases = [GlidePhase("grey", GREY, tuple(serpentine(geom, GLIDE_COLS, GLIDE_ROWS)))]
    n = len(phases[0].targets)
    if head_moves:
        for k, ((name, what), level) in enumerate(zip(HEAD_MOVES, (LIGHT, DARK, BLACK, GREY)), start=1):
            stops = tuple(serpentine(geom, HEAD_MOVE_COLS, HEAD_MOVE_ROWS, first=n))
            prompt = (f"Head round {k} of {len(HEAD_MOVES)}: about 20 seconds.", what,
                      "Hold your head there for the whole round. Follow the dot with your EYES only.")  # fmt: skip
            phases.append(GlidePhase(f"head-{name}", level, stops, name, prompt))
            n += len(stops)
    else:
        for name, level in (("light", LIGHT), ("dark", DARK)):
            stops = tuple(serpentine(geom, HEAD_MOVE_COLS, HEAD_MOVE_ROWS, first=n))
            phases.append(GlidePhase(name, level, stops))
            n += len(stops)
    return phases


class Aborted(Exception):
    """The user pressed Esc."""


class Display(Protocol):
    background: int  # grey level behind the dots; target() draws on it

    def open(self) -> None: ...
    def message(self, lines: list[str], level: int = 40) -> None: ...
    def target(self, x: float, y: float, progress: float, sampling: bool) -> None: ...
    def dot(self, points: list[tuple[float, float, tuple[int, int, int], int]], lines: list[str]) -> None: ...
    def fill(self, level: int) -> None: ...
    def poll(self, wait_ms: int = 1) -> int: ...
    def close(self) -> None: ...


ESC = 27
SPACE = 32
CLICK = 256  # left mouse button, from Display.poll (outside the 0-255 key range)


class OpenCvDisplay:
    """Borderless full-screen window on the primary monitor, in physical pixels."""

    NAME = "WebCamGaze"

    def __init__(self, geom: ScreenGeometry) -> None:
        self.w, self.h = geom.width_px, geom.height_px
        self.canvas = np.zeros((self.h, self.w, 3), np.uint8)
        self._cv2 = None
        self.rect: list[int] | None = None  # where the window really landed, for the run record
        self._clicked = False
        self.on_click = None  # called with screen (x, y) on each left click in the window
        self.rec_mark: str | None = None  # e.g. "REC Beam": red dot and label top-left while gaze is recorded
        self.ring_hz = 15.0  # most redraws per second while a dot's ring shrinks
        self._last_target: tuple | None = None
        self._t_drawn = 0.0
        self.background = 40  # grey level behind the dots
        self._drawn: tuple[int, int, int, int] | None = None  # box of the last dot drawn on the current background

    def open(self) -> None:
        import cv2

        from webcamgaze.screen import enable_dpi_awareness

        enable_dpi_awareness()
        self._cv2 = cv2
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.NAME, 0, 0)
        cv2.setWindowProperty(self.NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(self.NAME, self._on_mouse)
        self.fill(40)
        self.poll(50)
        try:
            x, y, w, h = cv2.getWindowImageRect(self.NAME)
            self.rect = [int(x), int(y), int(w), int(h)]
        except cv2.error:
            self.rect = None

    def _show(self) -> None:
        if self.rec_mark:
            cv2 = self._cv2
            cv2.circle(self.canvas, (28, 28), 10, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(self.canvas, self.rec_mark, (46, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        self._cv2.imshow(self.NAME, self.canvas)

    def _text(self, lines: list[str], y0: int | None = None, colour=(230, 230, 230)) -> None:
        cv2 = self._cv2
        scale = max(0.8, self.h / 900)
        thick = max(1, int(scale * 2))
        step = int(48 * scale)
        y = y0 if y0 is not None else self.h // 2 - step * len(lines) // 2
        for line in lines:
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.putText(self.canvas, line, ((self.w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
            y += step

    def message(self, lines: list[str], level: int | None = None) -> None:
        level = self.background if level is None else level
        self._last_target = None
        self._drawn = None
        self.canvas[:] = level
        self._text(lines, colour=(25, 25, 25) if level > 128 else (230, 230, 230))
        self._show()

    def fill(self, level: int) -> None:
        self._last_target = None
        self._drawn = None
        self.canvas[:] = level
        self._show()

    def target(self, x: float, y: float, progress: float, sampling: bool) -> None:
        cv2 = self._cv2
        c = (int(round(x)), int(round(y)))
        r = 0 if sampling else int(14 + 70 * (1.0 - progress))
        now = time.perf_counter()
        last = self._last_target
        if last is not None and last[0] == c and last[2] == sampling:
            # Same dot: redraw only when the shrinking ring has moved and enough time has passed. Each
            # redraw of a full-screen picture cost camera frames on Ron's PC (capture test, 2026-12-17).
            if last[1] == r or now - self._t_drawn < 1.0 / self.ring_hz:
                return
        self._last_target = (c, r, sampling)
        self._t_drawn = now
        bg = self.background
        if self._drawn is not None and self._drawn[0] == bg:
            # Same background: wipe only where the last dot was. A full wipe of a 3440x1440 picture on
            # every step of a gliding dot is slow enough to cost camera frames.
            _, x0, y0, half = self._drawn
            self.canvas[max(0, y0 - half) : y0 + half + 1, max(0, x0 - half) : x0 + half + 1] = bg
        else:
            self.canvas[:] = bg
        self._drawn = (bg, c[0], c[1], max(r, 14) + 6)
        if not sampling:
            cv2.circle(self.canvas, c, r, (30, 30, 30) if bg > 128 else (230, 230, 230), 4, cv2.LINE_AA)
        cv2.circle(self.canvas, c, 14, (60, 60, 235), -1, cv2.LINE_AA)
        cv2.circle(self.canvas, c, 3, (255, 255, 255), -1, cv2.LINE_AA)
        self._show()

    def dot(self, points, lines) -> None:
        cv2 = self._cv2
        self._last_target = None
        self._drawn = None
        self.canvas[:] = 40
        for gx in range(1, 6):
            cv2.line(self.canvas, (gx * self.w // 6, 0), (gx * self.w // 6, self.h), (60, 60, 60), 1)
        for gy in range(1, 4):
            cv2.line(self.canvas, (0, gy * self.h // 4), (self.w, gy * self.h // 4), (60, 60, 60), 1)
        for x, y, colour, r in points:
            cv2.circle(self.canvas, (int(x), int(y)), r, colour, -1 if r < 20 else 3, cv2.LINE_AA)
        self._text(lines, y0=int(60 * max(0.8, self.h / 900)))
        self._show()

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event == self._cv2.EVENT_LBUTTONDOWN:
            self._clicked = True
            if self.on_click is not None:
                ox, oy = (self.rect[0], self.rect[1]) if self.rect else (0, 0)
                self.on_click(float(x + ox), float(y + oy))

    def poll(self, wait_ms: int = 1) -> int:
        """Key code (0-255; 255 means none), or CLICK if the left button was pressed and no key was."""
        key = self._cv2.waitKey(max(1, wait_ms)) & 0xFF
        if self._clicked:
            self._clicked = False
            if key == 255:
                return CLICK
        return key

    def close(self) -> None:
        if self._cv2 is not None:
            self._cv2.destroyWindow(self.NAME)
            self._cv2.waitKey(1)


class NullDisplay:
    """Headless stand-in for tests: presses Space at every prompt, never Esc."""

    def __init__(self, *_a, **_k) -> None:
        self.calls: list[str] = []
        self.rect: list[int] | None = None
        self.rec_mark: str | None = None
        self.background = 40
        self.drawn: list[tuple[float, float, int]] = []  # (x, y, background) of each target() call

    def open(self) -> None:
        self.calls.append("open")

    def message(self, lines, level=None) -> None:
        self.calls.append("message")

    def target(self, x, y, progress, sampling) -> None:
        self.drawn.append((x, y, self.background))

    def dot(self, points, lines) -> None:
        pass

    def fill(self, level) -> None:
        self.calls.append(f"fill{level}")

    def poll(self, wait_ms: int = 1) -> int:
        time.sleep(wait_ms / 1000.0)
        return SPACE

    def close(self) -> None:
        self.calls.append("close")
