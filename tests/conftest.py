import os
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np
import pytest

# MediaPipe's own test portrait (Apache-2.0), fetched at test time, never committed.
PORTRAIT_URL = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"


@pytest.fixture(scope="session")
def cache_dir(tmp_path_factory) -> Path:
    d = Path(os.environ.get("WEBCAMGAZE_TEST_CACHE", tmp_path_factory.mktemp("cache")))
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session", autouse=True)
def isolated_home(tmp_path_factory, cache_dir):
    os.environ["WEBCAMGAZE_HOME"] = str(tmp_path_factory.mktemp("home"))
    # Reuse a cached model between runs when one is present.
    cached = cache_dir / "face_landmarker.task"
    if cached.exists():
        os.environ["WEBCAMGAZE_MODEL"] = str(cached)
    yield


@pytest.fixture(scope="session")
def model(cache_dir):
    from webcamgaze import model as M

    try:
        p = M.model_path()
    except Exception as e:  # offline
        pytest.skip(f"model unavailable: {e}")
    target = cache_dir / "face_landmarker.task"
    if not target.exists():
        target.write_bytes(Path(p).read_bytes())
    return p


@pytest.fixture(scope="session")
def portrait(cache_dir):
    import cv2

    path = cache_dir / "portrait.jpg"
    if not path.exists():
        try:
            urllib.request.urlretrieve(PORTRAIT_URL, path)
        except Exception as e:
            pytest.skip(f"test portrait unavailable: {e}")
    img = cv2.imread(str(path))
    assert img is not None
    return img


def moving_face_frames(portrait, n=90, width=640, height=480):
    """A face that drifts and scales a little, with per-frame sensor-like noise."""
    import cv2

    frames = []
    for i in range(n):
        s = 0.5 + 0.04 * np.sin(i / 10)
        dx, dy = 25 * np.sin(i / 7), 8 * np.cos(i / 9)
        m = np.float32(
            [[s, 0, (width - portrait.shape[1] * s) / 2 + dx], [0, s, (height - portrait.shape[0] * s) / 2 + dy]]
        )
        f = cv2.warpAffine(portrait, m, (width, height), borderValue=(40, 40, 40))
        noise = np.random.default_rng(i).integers(-2, 3, f.shape)
        frames.append(np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return frames


class FakeCamera:
    """Same interface as webcamgaze.camera.Camera, fed from a list of frames at a fixed rate."""

    def __init__(self, frames, fps=30.0, mode="latest", queue_size=120, loop=True):
        from webcamgaze.camera import Frame

        self._Frame = Frame
        self.frames = frames
        self.fps = fps
        self.mode = mode
        self.queue_size = queue_size
        self.loop = loop
        self.delivered = 0
        self.dropped = 0
        self.error = None
        self._latest = None
        self._queue = deque()
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self.info = {
            "index": -1,
            "backend": "fake",
            "width": frames[0].shape[1],
            "height": frames[0].shape[0],
            "fourcc": "FAKE",
            "reported_fps": fps,
        }

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self.info

    def _run(self):
        period = 1.0 / self.fps
        nxt = time.perf_counter()
        seq = 0
        while not self._stop.is_set():
            i = seq % len(self.frames)
            if not self.loop and seq >= len(self.frames):
                self.error = "end of frames"
                with self._cond:
                    self._cond.notify_all()
                return
            fr = self._Frame(seq, time.perf_counter_ns(), self.frames[i])
            seq += 1
            with self._cond:
                self.delivered += 1
                if self.mode == "latest":
                    self._latest = fr
                elif len(self._queue) >= self.queue_size:
                    self.dropped += 1
                else:
                    self._queue.append(fr)
                self._cond.notify_all()
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def latest_after(self, seq, timeout=1.0):
        end = time.monotonic() + timeout
        with self._cond:
            while self._latest is None or self._latest.seq <= seq:
                left = end - time.monotonic()
                if left <= 0 or self.error:
                    return None
                self._cond.wait(left)
            return self._latest

    def next(self, timeout=1.0):
        end = time.monotonic() + timeout
        with self._cond:
            while not self._queue:
                left = end - time.monotonic()
                if left <= 0 or self.error:
                    return None
                self._cond.wait(left)
            return self._queue.popleft()

    def backlog(self):
        with self._cond:
            return len(self._queue)

    def stop(self):
        self._stop.set()
