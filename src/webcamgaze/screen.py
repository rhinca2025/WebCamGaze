"""Screen geometry: pixels, centimetres and visual angle.

Gaze accuracy is judged in degrees of visual angle, because that is what the
eye and the camera actually resolve; pixels per degree then depends on screen
size and seating distance. The defaults describe the target desk: an MSI
MAG401QR (40-inch, 3440x1440, 0.2724 mm pixel pitch) viewed from 60 cm, with
the eyes level with the screen centre.

Angles use a yaw-then-pitch convention measured from the eye:
  h = atan2(dx, D)                 horizontal, positive to the right
  v = atan2(dy, sqrt(D^2 + dx^2))  vertical, positive downward (screen y grows down)
where dx, dy are centimetres from the point straight ahead of the eye and D is
the eye-to-screen distance. The calibration regresses these angles, not pixels,
because they are closer to linear in eye rotation, especially near the edges of
a wide screen.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass

# MSI MAG401QR: 3440x1440 at 0.2724 mm per pixel.
DEFAULT_PX = (3440, 1440)
DEFAULT_PITCH_CM = 0.02724
DEFAULT_DISTANCE_CM = 60.0


@dataclass(frozen=True)
class ScreenGeometry:
    width_px: int = DEFAULT_PX[0]
    height_px: int = DEFAULT_PX[1]
    width_cm: float = DEFAULT_PX[0] * DEFAULT_PITCH_CM
    height_cm: float = DEFAULT_PX[1] * DEFAULT_PITCH_CM
    distance_cm: float = DEFAULT_DISTANCE_CM
    # Point straight ahead of the eyes, in screen pixels. None means screen centre.
    eye_x_px: float | None = None
    eye_y_px: float | None = None

    @property
    def cm_per_px_x(self) -> float:
        return self.width_cm / self.width_px

    @property
    def cm_per_px_y(self) -> float:
        return self.height_cm / self.height_px

    @property
    def eye_px(self) -> tuple[float, float]:
        ex = self.width_px / 2 if self.eye_x_px is None else self.eye_x_px
        ey = self.height_px / 2 if self.eye_y_px is None else self.eye_y_px
        return ex, ey

    def to_deg(self, x: float, y: float) -> tuple[float, float]:
        ex, ey = self.eye_px
        dx = (x - ex) * self.cm_per_px_x
        dy = (y - ey) * self.cm_per_px_y
        d = self.distance_cm
        h = math.atan2(dx, d)
        v = math.atan2(dy, math.hypot(d, dx))
        return math.degrees(h), math.degrees(v)

    def to_px(self, h_deg: float, v_deg: float) -> tuple[float, float]:
        ex, ey = self.eye_px
        d = self.distance_cm
        h = max(-89.0, min(89.0, h_deg))
        v = max(-89.0, min(89.0, v_deg))
        dx = d * math.tan(math.radians(h))
        dy = math.tan(math.radians(v)) * math.hypot(d, dx)
        return ex + dx / self.cm_per_px_x, ey + dy / self.cm_per_px_y

    def ray(self, x: float, y: float) -> tuple[float, float, float]:
        ex, ey = self.eye_px
        return ((x - ex) * self.cm_per_px_x, (y - ey) * self.cm_per_px_y, self.distance_cm)

    def angle_between_px(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        """Visual angle in degrees between two screen points, seen from the eye."""
        return angle_between(self.ray(*a), self.ray(*b))

    def px_per_deg_centre(self) -> float:
        return self.distance_cm * math.tan(math.radians(1.0)) / self.cm_per_px_x

    def region(self, x: float) -> str:
        """'centre' for the middle third of the width, 'outer' for the two side thirds."""
        third = self.width_px / 3
        return "centre" if third <= x < 2 * third else "outer"

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ScreenGeometry":
        return ScreenGeometry(**{k: d[k] for k in ScreenGeometry.__dataclass_fields__ if k in d})


def angle_between(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    ax, ay, az = a
    bx, by, bz = b
    cross = math.sqrt((ay * bz - az * by) ** 2 + (az * bx - ax * bz) ** 2 + (ax * by - ay * bx) ** 2)
    dot = ax * bx + ay * by + az * bz
    return math.degrees(math.atan2(cross, dot))


def angle_between_deg(h1: float, v1: float, h2: float, v2: float, distance_cm: float = DEFAULT_DISTANCE_CM) -> float:
    """Visual angle between two (h, v) directions in this module's convention."""

    def ray(h: float, v: float) -> tuple[float, float, float]:
        dx = distance_cm * math.tan(math.radians(h))
        dy = math.tan(math.radians(v)) * math.hypot(distance_cm, dx)
        return (dx, dy, distance_cm)

    return angle_between(ray(h1, v1), ray(h2, v2))


def enable_dpi_awareness() -> None:
    """Make Windows report and draw in physical pixels, whatever the scaling setting.

    Without this, a 150% scaled 3440x1440 screen looks like 2293x960 to the
    process, and full-screen targets land in the wrong physical place.
    """
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2
        return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def primary_screen_px() -> tuple[int, int] | None:
    """Physical pixel size of the primary monitor on Windows, else None."""
    if sys.platform != "win32":
        return None
    import ctypes

    enable_dpi_awareness()
    w = ctypes.windll.user32.GetSystemMetrics(0)
    h = ctypes.windll.user32.GetSystemMetrics(1)
    return (int(w), int(h)) if w and h else None


def windows_scale_percent() -> int | None:
    """Scaling of the primary monitor in percent (100, 125, 150 ...) on Windows."""
    if sys.platform != "win32":
        return None
    import ctypes

    try:
        enable_dpi_awareness()
        hdc = ctypes.windll.user32.GetDC(0)
        dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
        ctypes.windll.user32.ReleaseDC(0, hdc)
        return round(dpi * 100 / 96)
    except (AttributeError, OSError):
        return None


def build_geometry(
    screen_px: tuple[int, int] | None = None,
    screen_cm: tuple[float, float] | None = None,
    distance_cm: float = DEFAULT_DISTANCE_CM,
) -> ScreenGeometry:
    """Geometry from explicit values, falling back to the primary screen and the MAG401QR pitch."""
    px = screen_px or primary_screen_px() or DEFAULT_PX
    if screen_cm is None:
        screen_cm = (px[0] * DEFAULT_PITCH_CM, px[1] * DEFAULT_PITCH_CM)
    return ScreenGeometry(int(px[0]), int(px[1]), float(screen_cm[0]), float(screen_cm[1]), float(distance_cm))
