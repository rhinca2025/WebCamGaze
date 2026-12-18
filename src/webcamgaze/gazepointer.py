"""GazePointer (GazeFlow) as a gaze source, behind the same scoring as the webcam and Beam.

GazePointer is a free webcam eye tracker for Windows that you install,
calibrate and run yourself. It is closed source, free for non-commercial use
(Creative Commons BY-NC 2.0 on its SourceForge page) and has not been updated
since 2019. None of its code is part of this project: this module is our own
small client for the data feed GazePointer serves on this PC, written from the
public description of that feed (TCP on 127.0.0.1, port 43333):

* the client sends the three bytes ``xml``, then its AppKey as a .NET string
  (a 7-bit variable-length byte count, then UTF-8);
* GazePointer answers with one such string, starting ``ok`` when accepted;
* then every sample is one such string holding a small XML document with
  GazeX, GazeY, HeadX, HeadY, HeadZ, HeadYaw, HeadPitch and HeadRoll.

The feed has no timestamps, no confidence and no blinks, so a sample's time is
when we received it, and a sample counts as tracked when its gaze is a finite
number. Units are not documented: GazeX/GazeY are screen pixels, but GazePointer
may report them in Windows' scaled (logical) pixels rather than the physical
pixels we draw in. ``coords`` picks one, and "auto" works it out (see
``guess_scale`` and ``evaluate.evaluate_gazepointer_run``).

Uses only the Python standard library. Nothing is sent anywhere but 127.0.0.1.
"""

from __future__ import annotations

import math
import socket
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from webcamgaze.beam import BeamLoop, BeamRec

HOST = "127.0.0.1"
PORT = 43333
DEMO_KEY = "AppKeyDemo"  # GazeFlow's documented key for testing
FIELDS = ("GazeX", "GazeY", "HeadX", "HeadY", "HeadZ", "HeadYaw", "HeadPitch", "HeadRoll")
MAX_MESSAGE = 1 << 20

NOT_RUNNING = (
    "Could not reach GazePointer on 127.0.0.1:{port} ({err}). Start GazePointer, calibrate it, "
    "and leave it running (it can stay in the background), then try again."
)


def encode_len(n: int) -> bytes:
    """.NET BinaryWriter's 7-bit variable-length integer."""
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def encode_string(s: str) -> bytes:
    data = s.encode("utf-8")
    return encode_len(len(data)) + data


class Stream:
    """Reads .NET length-prefixed strings from a socket."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.buf = bytearray()

    def _exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("GazePointer closed the connection")
            self.buf += chunk
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def read_len(self) -> int:
        n = shift = 0
        for _ in range(5):
            b = self._exact(1)[0]
            n |= (b & 0x7F) << shift
            if not b & 0x80:
                return n
            shift += 7
        raise ValueError("bad length prefix from GazePointer")

    def read_string(self) -> str:
        n = self.read_len()
        if n > MAX_MESSAGE:
            raise ValueError(f"message of {n} bytes from GazePointer is too large")
        return self._exact(n).decode("utf-8", errors="replace")


def parse_sample(text: str) -> dict[str, float] | None:
    """The eight numbers in one GazePointer message, or None if it isn't a gaze sample."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    out = {}
    for name in FIELDS:
        el = root.find(f".//{name}")
        if el is None or el.text is None:
            return None
        try:
            out[name] = float(el.text.strip().replace(",", "."))
        except ValueError:
            out[name] = math.nan
    return out


class GazeFlowClient:
    """One connection to GazePointer's data feed."""

    def __init__(self, host: str = HOST, port: int = PORT, app_key: str = DEMO_KEY, timeout_s: float = 5.0) -> None:
        self.host, self.port, self.app_key, self.timeout_s = host, port, app_key, timeout_s
        self.sock: socket.socket | None = None
        self.stream: Stream | None = None
        self.reply: str | None = None

    def connect(self) -> str:
        try:
            self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except OSError as e:
            raise RuntimeError(NOT_RUNNING.format(port=self.port, err=e)) from e
        self.sock.sendall(b"xml" + encode_string(self.app_key))
        self.stream = Stream(self.sock)
        try:
            self.reply = self.stream.read_string()
        except (OSError, ValueError, ConnectionError) as e:
            self.close()
            raise RuntimeError(f"GazePointer did not answer ({e}). Is it running and calibrated?") from e
        if not self.reply.lower().startswith("ok"):
            self.close()
            raise RuntimeError(f"GazePointer refused the connection: {self.reply.strip()[:200]}")
        self.sock.settimeout(1.0)
        return self.reply

    def read(self) -> dict[str, float] | None:
        """The next sample; None on a message that isn't one. Raises when the feed ends."""
        assert self.stream is not None
        return parse_sample(self.stream.read_string())

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = self.stream = None


def cursor_pos() -> tuple[int, int] | None:
    """The mouse cursor in physical pixels (our process is DPI aware), on Windows only."""
    try:
        import ctypes

        pt = (ctypes.c_long * 2)()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt[0]), int(pt[1])
    except (AttributeError, OSError):
        pass
    return None


def guess_scale(pairs: list[tuple[float, float, float, float]], scaling: float) -> float | None:
    """Physical pixels per GazePointer pixel: 1, or Windows scaling (1.5 at 150%).

    GazePointer moves the mouse cursor to the gaze point, so the cursor (read in
    physical pixels) against the reported gaze shows which one it uses. Pairs
    are (gaze_x, gaze_y, cursor_x, cursor_y). None when the cursor doesn't follow.
    """
    if scaling <= 1.01 or len(pairs) < 10:
        return 1.0 if scaling <= 1.01 else None
    a = np.asarray(pairs, dtype=np.float64)
    a = a[np.all(np.isfinite(a), axis=1) & (a[:, 0] > 50) & (a[:, 1] > 50)]
    if len(a) < 10:
        return None
    err = {s: float(np.median(np.hypot(a[:, 0] * s - a[:, 2], a[:, 1] * s - a[:, 3]))) for s in (1.0, scaling)}
    best = min(err, key=err.get)
    return best if err[best] < 0.5 * max(err.values()) else None


@dataclass
class GazePointerRec(BeamRec):
    raw: tuple[float, float] | None = None  # GazeX, GazeY as GazePointer sent them
    head: list[float] = field(default_factory=list)  # HeadX, HeadY, HeadZ, HeadYaw, HeadPitch, HeadRoll

    def to_dict(self) -> dict:
        d = super().to_dict()
        if self.raw is not None:
            d["rx"], d["ry"] = round(self.raw[0], 3), round(self.raw[1], 3)
        if self.head:
            d["head"] = [round(v, 4) for v in self.head]
        return d


class GazePointerLoop(BeamLoop):
    """Receives GazePointer samples; same attributes as BeamLoop, so the same screens run on it.

    ``scale`` is physical pixels per GazePointer pixel; None means work it out
    from the mouse cursor as samples arrive (falls back to 1).
    """

    def __init__(self, client: GazeFlowClient, t0_ns: int, rect: tuple[int, int, int, int], size_px: tuple[int, int],
                 scale: float | None = None, scaling: float = 1.0) -> None:  # fmt: skip
        super().__init__(None, None, t0_ns, rect, size_px, min_conf=3)
        self.name = "gazepointer"
        self.client, self.scale, self.scaling = client, scale, scaling
        self.auto = scale is None
        self.pairs: list[tuple[float, float, float, float]] = []

    def current_scale(self) -> float:
        return self.scale if self.scale is not None else 1.0

    def make_rec(self, s: dict[str, float], t_ms: float) -> GazePointerRec:
        gx, gy = s["GazeX"], s["GazeY"]
        ok = math.isfinite(gx) and math.isfinite(gy)
        sc = self.current_scale()
        gaze = None
        if ok:
            gaze = self._to_window(SimpleNamespace(x=gx * sc, y=gy * sc))
        head = [s[k] for k in FIELDS[2:]]
        return GazePointerRec(-1, t_ms, t_ms / 1000.0, 3 if ok else 0, gaze, gaze, face=ok, raw=(gx, gy) if ok else None, head=head)

    def run(self) -> None:
        try:
            while not self._halt.is_set():
                try:
                    s = self.client.read()
                except (TimeoutError, socket.timeout):
                    continue
                if s is None:
                    continue
                t_ms = (time.perf_counter_ns() - self.t0_ns) / 1e6
                if self.auto and len(self.pairs) < 300 and math.isfinite(s["GazeX"]):
                    c = cursor_pos()
                    if c is not None:
                        self.pairs.append((s["GazeX"], s["GazeY"], float(c[0]), float(c[1])))
                        if len(self.pairs) % 30 == 0:
                            g = guess_scale(self.pairs, self.scaling)
                            if g is not None:
                                self.scale = g
                rec = self.make_rec(s, t_ms)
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


def frames_at_scale(frames: list[dict], rect: tuple[int, int, int, int], size_px: tuple[int, int], scale: float) -> list[dict]:
    """Saved samples with x, y recomputed from GazePointer's raw numbers at another scale."""
    rx, ry, rw, rh = rect
    kx, ky = size_px[0] / rw if rw else 1.0, size_px[1] / rh if rh else 1.0
    out = []
    for f in frames:
        g = dict(f)
        if "rx" in f:
            g["x"] = (f["rx"] * scale - rx) * kx
            g["y"] = (f["ry"] * scale - ry) * ky
        out.append(g)
    return out

