"""Webcam capture on a background thread.

The capture thread never waits on the tracker. Two hand-off styles:
  * latest  - a single slot holding the newest frame (live use, benchmark W1)
  * queue   - every frame in order, bounded; overflow drops and counts frames
              (recording, where the session must hold every frame it tracked)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field

# Faster MSMF startup on Windows; must be set before cv2 initialises the backend.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

BACKENDS = {
    "msmf": cv2.CAP_MSMF,
    "dshow": cv2.CAP_DSHOW,
    "v4l2": cv2.CAP_V4L2,
    "any": cv2.CAP_ANY,
}


def default_backend() -> str:
    # DirectShow on Windows: on Ron's PC (capture test, 2026-12-17) it delivered MJPG at 1920x1080 and
    # 30 fps from both the BRIO and the C11Z together, with tracking and the calibration dots, where
    # Media Foundation lost half the frames as soon as both cameras ran. --backend msmf still works.
    return "dshow" if sys.platform == "win32" else "any"


@dataclass
class Frame:
    seq: int  # 0, 1, 2 ... in capture order, including dropped frames
    t_ns: int  # time.perf_counter_ns() just after the frame was read
    image: np.ndarray  # BGR uint8


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    backend: str = field(default_factory=default_backend)
    fourcc: str = "MJPG"  # most USB webcams only reach 30 fps at 720p and above in MJPG


def _fourcc_str(v: float) -> str:
    i = int(v)
    s = "".join(chr((i >> (8 * k)) & 0xFF) for k in range(4))
    return s if s.isprintable() else str(i)


def open_capture(cfg: CameraConfig) -> tuple[cv2.VideoCapture, dict]:
    cap = cv2.VideoCapture(cfg.index, BACKENDS[cfg.backend])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cfg.index} with backend {cfg.backend}")
    if cfg.fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    if cfg.fourcc and cfg.backend == "dshow":
        # DirectShow drivers can drop back to their default (often YUY2) when the size changes; on
        # Ron's PC MJPG asked before the size gave YUY2 at 1 fps (capture test, 2026-12-17).
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc))
    ok, img = cap.read()
    if not ok or img is None:
        cap.release()
        raise RuntimeError(f"Camera {cfg.index} opened but returned no frame")
    actual = {
        "index": cfg.index,
        "backend": cfg.backend,
        "requested": {"width": cfg.width, "height": cfg.height, "fps": cfg.fps, "fourcc": cfg.fourcc},
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "reported_fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "fourcc": _fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)),
    }
    return cap, actual


def open_capture_within(cfg: CameraConfig, timeout_s: float) -> tuple[cv2.VideoCapture, dict]:
    """open_capture, but give up after timeout_s instead of waiting forever.

    Some drivers (seen with MSMF at 3840x2160) open the camera and then never
    return a first frame. The stuck call cannot be cancelled; it is left on a
    daemon thread and the run stops with a clear error.
    """
    box: dict = {}

    def work() -> None:
        try:
            box["ok"] = open_capture(cfg)
        except Exception as e:  # handed back to the caller below
            box["err"] = e

    t = threading.Thread(target=work, name="camera-open", daemon=True)
    t.start()
    t.join(timeout_s)
    if "ok" in box:
        return box["ok"]
    if "err" in box:
        raise box["err"]
    raise RuntimeError(
        f"Camera {cfg.index} gave no frame within {timeout_s:g} s at {cfg.width}x{cfg.height} {cfg.fourcc} via {cfg.backend}. "
        "The driver may not support this mode with this backend; try the other backend (--backend msmf or --backend dshow)."
    )


class Camera:
    def __init__(self, cfg: CameraConfig, mode: str = "latest", queue_size: int = 120) -> None:
        if mode not in ("latest", "queue"):
            raise ValueError(mode)
        self.cfg = cfg
        self.mode = mode
        self.queue_size = queue_size
        self.info: dict = {}
        self.delivered = 0
        self.dropped = 0
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._queue: deque[Frame] = deque()
        self.error: str | None = None

    def start(self, open_timeout_s: float = 20.0) -> dict:
        self._cap, self.info = open_capture_within(self.cfg, open_timeout_s)
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()
        return self.info

    def _run(self) -> None:
        assert self._cap is not None
        seq = 0
        while not self._stop.is_set():
            ok, img = self._cap.read()
            t_ns = time.perf_counter_ns()
            if not ok or img is None:
                self.error = "camera stopped returning frames"
                with self._cond:
                    self._cond.notify_all()
                break
            frame = Frame(seq, t_ns, img)
            seq += 1
            with self._cond:
                self.delivered += 1
                if self.mode == "latest":
                    self._latest = frame
                else:
                    if len(self._queue) >= self.queue_size:
                        self.dropped += 1
                    else:
                        self._queue.append(frame)
                self._cond.notify_all()

    def latest_after(self, seq: int, timeout: float = 1.0) -> Frame | None:
        """Newest frame with a sequence number above seq, or None on timeout."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._latest is None or self._latest.seq <= seq:
                left = deadline - time.monotonic()
                if left <= 0 or self.error:
                    return None
                self._cond.wait(left)
            return self._latest

    def next(self, timeout: float = 1.0) -> Frame | None:
        """Oldest queued frame, or None on timeout."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._queue:
                left = deadline - time.monotonic()
                if left <= 0 or self.error:
                    return None
                self._cond.wait(left)
            return self._queue.popleft()

    def backlog(self) -> int:
        with self._cond:
            return len(self._queue)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _quiet_opencv(quiet: bool) -> None:
    try:
        lg = cv2.utils.logging
        lg.setLogLevel(lg.LOG_LEVEL_SILENT if quiet else lg.LOG_LEVEL_ERROR)
    except AttributeError:
        pass


def probe_mode(cfg: CameraConfig, timeout_s: float = 25.0, frames: int = 60) -> dict:
    """measure_mode in a child process, so a mode whose driver never answers is reported, not waited on."""
    cmd = [sys.executable, "-m", "webcamgaze.camera", json.dumps(asdict(cfg)), str(frames)]
    asked = f"{cfg.width}x{cfg.height}@{cfg.fps} {cfg.fourcc}"
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"requested": asked, "error": f"no answer within {timeout_s:g} s via {cfg.backend} (the driver stalled at this mode)"}
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    if out.returncode != 0 or not lines:
        tail = (out.stderr or "").strip().splitlines()[-1:] or ["no output"]
        return {"requested": asked, "error": f"probe failed: {tail[0][:300]}"}
    return json.loads(lines[-1])


def measure_mode(cfg: CameraConfig, warmup: int = 15, frames: int = 60) -> dict:
    """Open one mode and measure the frame rate the camera really delivers."""
    _quiet_opencv(True)  # probing missing indices is expected to fail
    try:
        cap, info = open_capture(cfg)
    except RuntimeError as e:
        return {"requested": f"{cfg.width}x{cfg.height}@{cfg.fps} {cfg.fourcc}", "error": str(e)}
    finally:
        _quiet_opencv(False)
    try:
        for _ in range(warmup):
            cap.read()
        t0 = time.perf_counter()
        n = 0
        for _ in range(frames):
            ok, _img = cap.read()
            if not ok:
                break
            n += 1
        dt = time.perf_counter() - t0
        info["measured_fps"] = round(n / dt, 2) if dt > 0 else 0.0
    finally:
        cap.release()
    return info


if __name__ == "__main__":  # used by probe_mode: python -m webcamgaze.camera '<CameraConfig JSON>' <frames>
    print(json.dumps(measure_mode(CameraConfig(**json.loads(sys.argv[1])), frames=int(sys.argv[2]))), flush=True)
