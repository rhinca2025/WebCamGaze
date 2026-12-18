"""Phase 1 live runs: show targets, track every frame, save what happened.

A run folder holds:
  meta.json        kind (calibration or validation), screen, camera, timing
  targets.jsonl    per target: index, screen x and y, and when it appeared,
                   when sampling started and when it ended (ms since run start)
  frames.jsonl     per tracked frame: capture time, tracker time and, when a
                   calibration was live, the gaze it produced and how long after
                   capture that gaze was ready (gate W5)
  landmarks.bin    raw tracker output per frame, as in a Phase 0 session

No images are stored, only face landmarks, so a run is small (about 6 KB per
frame) and holds no picture of the face. Fitting and scoring always work from
the saved run, so `wcg refit` gives exactly what the live run reported.

All times share one clock: time.perf_counter_ns() at run start is zero, and the
camera thread stamps frames on the same clock.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from webcamgaze.camera import Camera
from webcamgaze.features import gaze_features
from webcamgaze.filters import BlinkHold, OneEuro2D, OneEuroParams
from webcamgaze.gazemodel import GazeModel
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import CLICK, ESC, SPACE, Aborted, Display, Target
from webcamgaze.tracker import RAW_BYTES, RAW_FLOATS, FaceTracker

FORMAT_VERSION = 1
SECOND_DIR = "camera2"  # subfolder of a run folder holding the second camera's view


@dataclass
class Timing:
    settle_s: float = 1.0  # target shown, eyes travelling and settling: not used
    sample_s: float = 1.0  # target held still: frames used for fitting and scoring
    start_delay_s: float = 0.6  # blank pause after Space, before the first target
    # Click-to-confirm dots (calibration): the user clicks, or presses Space, once
    # they are looking at the dot. Frames from click_window_s before the click to
    # click_gap_s before it are used, and never earlier than click_floor_s after
    # the dot appeared (eyes still travelling). Clicks before click_min_s are ignored.
    click_min_s: float = 1.0
    click_floor_s: float = 0.6
    click_window_s: float = 0.8
    click_gap_s: float = 0.1
    # Gliding calibration: the dot glides between stops at about glide_deg_s
    # (easing in and out), redrawn glide_hz times a second, and rests at each stop
    # for stop_settle_s (not used) then stop_sample_s (used). A glide frame is
    # labelled with where the dot was glide_lag_s before the frame, the eyes'
    # delay in following a moving dot; the first glide_skip_s of each glide,
    # before the eyes start moving, is not used.
    glide_deg_s: float = 20.0
    glide_hz: float = 30.0
    glide_lag_s: float = 0.12
    glide_skip_s: float = 0.25
    stop_settle_s: float = 0.4
    stop_sample_s: float = 0.7
    glide_intro_s: float = 1.5  # a phase that starts by itself shows its new brightness this long first

    def to_dict(self) -> dict:
        return {
            "settle_s": self.settle_s, "sample_s": self.sample_s, "start_delay_s": self.start_delay_s,
            "click_min_s": self.click_min_s, "click_floor_s": self.click_floor_s,
            "click_window_s": self.click_window_s, "click_gap_s": self.click_gap_s,
            "glide_deg_s": self.glide_deg_s, "glide_hz": self.glide_hz, "glide_lag_s": self.glide_lag_s,
            "glide_skip_s": self.glide_skip_s, "stop_settle_s": self.stop_settle_s, "stop_sample_s": self.stop_sample_s,
        }  # fmt: skip

    def click_window_ms(self, t_on_ms: float, t_click_ms: float) -> tuple[float, float]:
        """Sampling window (start, end) in ms for a dot shown at t_on and clicked at t_click."""
        start = max(t_on_ms + self.click_floor_s * 1000.0, t_click_ms - self.click_window_s * 1000.0)
        end = t_click_ms - self.click_gap_s * 1000.0
        return start, max(start, end)


class GazeEstimator:
    """Model plus filter: one feature vector in, one screen point out.

    Blinks are not passed to the filter; the last estimate is held instead, so a
    blink neither drags the point down nor resets the smoothing.
    """

    def __init__(self, model: GazeModel, geom: ScreenGeometry, params: OneEuroParams | None = None) -> None:
        self.model = model
        self.geom = geom
        self.filter = OneEuro2D(params)
        self.hold = BlinkHold()
        self.last: tuple[float, float, float, float] | None = None  # x, y, h, v
        self.adapter = None  # adapt.ClickAdapter: sees the gaze before correction, then corrects it

    def update(self, feats: np.ndarray, t_s: float) -> tuple[tuple[float, float, float, float] | None, bool]:
        if self.hold(self.model.is_blink(feats), t_s):
            return self.last, True
        h, v = self.model.predict_one(feats)
        hf, vf = _corrected(self.adapter, *self.filter(h, v, t_s))
        x, y = self.geom.to_px(hf, vf)
        self.last = (x, y, hf, vf)
        return self.last, False

    def reset(self) -> None:
        self.filter.reset()
        self.hold.reset()
        self.last = None


def _corrected(adapter, h: float, v: float) -> tuple[float, float]:
    if adapter is None:
        return h, v
    adapter.observe(h, v)
    return adapter.apply(h, v)


def fusion_weights(cv_deg: list[float]) -> list[float]:
    """Weights for averaging the views' estimates: inverse squared cross-validated error."""
    inv = [1.0 / max(float(e), 0.1) ** 2 for e in cv_deg]
    total = sum(inv)
    return [round(v / total, 4) for v in inv]


def fuse(preds: list[tuple[float, float] | None], weights: list[float]) -> tuple[float, float] | None:
    """Weighted mean of the views' (h, v) estimates that exist; None when none do."""
    got = [(p, w) for p, w in zip(preds, weights) if p is not None]
    if not got:
        return None
    total = sum(w for _, w in got)
    return (sum(p[0] * w for p, w in got) / total, sum(p[1] * w for p, w in got) / total)


class DualEstimator:
    """Two cameras, one gaze point: each camera's own calibration, averaged, then filtered.

    The first camera's tracker thread drives it: on each of its frames it takes
    the second camera's newest estimate if that frame was captured within
    ``max_dt_s``, averages the two with the calibration's weights, and filters
    the result. When one camera has no estimate (blink, face lost, too old) the
    other is used alone.
    """

    records_gaze = True

    def __init__(self, models: tuple[GazeModel, GazeModel], weights: list[float], geom: ScreenGeometry,
                 params: OneEuroParams | None = None, max_dt_s: float = 0.05) -> None:  # fmt: skip
        self.models, self.weights, self.geom, self.max_dt_s = models, weights, geom, max_dt_s
        self.filter = OneEuro2D(params)
        self.holds = (BlinkHold(), BlinkHold())
        self.last: tuple[float, float, float, float] | None = None
        self._second: tuple[float, tuple[float, float] | None] | None = None  # (t_s, estimate)
        self._lock = threading.Lock()
        self.model = models[0]  # for code that reports the primary model
        self.adapter = None  # adapt.ClickAdapter, as for GazeEstimator

    def _estimate(self, k: int, feats: np.ndarray, t_s: float) -> tuple[float, float] | None:
        m = self.models[k]
        return None if self.holds[k](m.is_blink(feats), t_s) else m.predict_one(feats)

    def feed_second(self, feats: np.ndarray, t_s: float) -> None:
        est = self._estimate(1, feats, t_s)
        with self._lock:
            self._second = (t_s, est)

    def update(self, feats: np.ndarray, t_s: float) -> tuple[tuple[float, float, float, float] | None, bool]:
        first = self._estimate(0, feats, t_s)
        with self._lock:
            sec = self._second
        second = sec[1] if sec is not None and abs(sec[0] - t_s) <= self.max_dt_s else None
        hv = fuse([first, second], self.weights)
        if hv is None:
            return self.last, True
        hf, vf = _corrected(self.adapter, *self.filter(hv[0], hv[1], t_s))
        x, y = self.geom.to_px(hf, vf)
        self.last = (x, y, hf, vf)
        return self.last, False

    def second_feed(self) -> "SecondFeed":
        return SecondFeed(self)

    def reset(self) -> None:
        self.filter.reset()
        for h in self.holds:
            h.reset()
        self.last = None
        with self._lock:
            self._second = None


class SecondFeed:
    """What the second camera's tracker thread calls: it only hands its estimate over."""

    records_gaze = False

    def __init__(self, dual: DualEstimator) -> None:
        self.dual = dual

    def update(self, feats: np.ndarray, t_s: float) -> tuple[None, bool]:
        self.dual.feed_second(feats, t_s)
        return None, False


@dataclass
class FrameRec:
    idx: int
    seq: int
    t_ms: float  # capture time since run start
    face: bool
    track_ms: float
    gaze: tuple[float, float] | None = None
    gaze_ms: float | None = None  # capture to gaze sample ready
    blink: bool = False
    brightness: float = 0.0  # mean grey level of the frame, for the screen-flash latency check

    def to_dict(self) -> dict:
        d = {"idx": self.idx, "seq": self.seq, "t_ms": round(self.t_ms, 3), "face": self.face, "track_ms": round(self.track_ms, 3),
             "brightness": round(self.brightness, 2)}  # fmt: skip
        if self.gaze is not None:
            d["x"], d["y"] = round(self.gaze[0], 2), round(self.gaze[1], 2)
        if self.gaze_ms is not None:
            d["gaze_ms"] = round(self.gaze_ms, 3)
        if self.blink:
            d["blink"] = True
        return d


class TrackerLoop(threading.Thread):
    """Tracks the newest camera frame continuously and keeps every result."""

    def __init__(self, cam: Camera, tracker: FaceTracker, t0_ns: int, estimator=None, name: str = "tracker", recording: threading.Event | None = None) -> None:
        super().__init__(name=name, daemon=True)
        self.cam, self.tracker, self.t0_ns, self.estimator = cam, tracker, t0_ns, estimator
        self.frames: list[FrameRec] = []
        self.raw = bytearray()
        self.size: tuple[int, int] | None = None
        self.latest: FrameRec | None = None
        self._error: str | None = None
        # A second camera's loop shares the first one's event, so both record together.
        self.recording = recording or threading.Event()
        self.partner: TrackerLoop | None = None  # the second camera's loop, set on the first
        self._halt = threading.Event()
        self._lock = threading.Lock()

    @property
    def error(self) -> str | None:
        """This loop's failure, or the second camera's (named as such)."""
        if self._error:
            return self._error
        p = self.partner
        return f"second camera: {p.error}" if p is not None and p.error else None

    @error.setter
    def error(self, v: str | None) -> None:
        self._error = v

    def face_now(self) -> bool:
        """The newest frame shows a face, on both cameras when there are two."""
        rec = self.latest
        ok = rec is not None and rec.face
        if self.partner is not None:
            ok = ok and self.partner.face_now()
        return ok

    def run(self) -> None:
        last_seq = -1
        try:
            while not self._halt.is_set():
                f = self.cam.latest_after(last_seq, timeout=0.5)
                if f is None:
                    if self.cam.error:
                        self.error = self.cam.error
                        return
                    continue
                last_seq = f.seq
                t_ms = (f.t_ns - self.t0_ns) / 1e6
                # MediaPipe wants strictly increasing ms for the tracker's whole life,
                # across runs too, so use the absolute clock rather than run time.
                mp_t = max(f.t_ns // 1_000_000, getattr(self.tracker, "_last_t", -1) + 1)
                a = time.perf_counter_ns()
                res = self.tracker.process(f.image, mp_t)
                b = time.perf_counter_ns()
                h, w = f.image.shape[:2]
                small = cv2.resize(f.image, (64, 36), interpolation=cv2.INTER_AREA)
                rec = FrameRec(-1, f.seq, t_ms, res.landmarks is not None, (b - a) / 1e6, brightness=float(small.mean()))
                if res.landmarks is not None and self.estimator is not None:
                    feats = gaze_features(res.landmarks, res.matrix, w, h)
                    out, blink = self.estimator.update(feats, t_ms / 1000.0)
                    if getattr(self.estimator, "records_gaze", True):
                        rec.gaze_ms = (time.perf_counter_ns() - f.t_ns) / 1e6
                        rec.blink = blink
                    if out is not None:
                        rec.gaze = (out[0], out[1])
                with self._lock:
                    self.latest = rec
                    if self.recording.is_set():
                        rec.idx = len(self.frames)
                        self.frames.append(rec)
                        self.raw += res.raw_record()
                        self.size = (w, h)
        except Exception as e:  # surface tracker failures to the UI thread
            self.error = f"{type(e).__name__}: {e}"

    def stop(self) -> None:
        self._halt.set()  # not "_stop": threading.Thread uses that name itself on Python 3.11
        self.join(timeout=3)
        if self.partner is not None:
            self.partner.stop()


@dataclass
class RunData:
    kind: str
    meta: dict
    targets: list[dict]
    frames: list[dict]
    landmarks: np.ndarray  # (n, RAW_FLOATS) float32
    folder: Path | None = None
    extra: dict = field(default_factory=dict)

    def features(self) -> tuple[np.ndarray, np.ndarray]:
        """(n, FEATURE_DIM) features and a face mask, recomputed from landmarks."""
        from webcamgaze.features import FEATURE_DIM, NUM_LANDMARKS

        w, h = self.meta["frame_size"]
        n = len(self.landmarks)
        out = np.zeros((n, FEATURE_DIM))
        face = self.landmarks[:, 0] > 0.5 if n else np.zeros(0, bool)
        for i in np.flatnonzero(face):
            rec = self.landmarks[i]
            lm = rec[1 : 1 + NUM_LANDMARKS * 3].reshape(NUM_LANDMARKS, 3)
            mat = rec[1 + NUM_LANDMARKS * 3 :].reshape(4, 4)
            out[i] = gaze_features(lm, mat if np.any(mat) else None, w, h)
        return out, face

    second: "RunData | None" = None  # the second camera's view of the same run, saved in SECOND_DIR

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        if self.second is not None:
            self.second.save(folder / SECOND_DIR)
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        with open(folder / "targets.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for t in self.targets:
                f.write(json.dumps(t) + "\n")
        with open(folder / "frames.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in self.frames:
                f.write(json.dumps(r) + "\n")
        (folder / "landmarks.bin").write_bytes(np.ascontiguousarray(self.landmarks, dtype=np.float32).tobytes())
        self.folder = folder
        return folder

    @staticmethod
    def load(folder: Path) -> "RunData":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        targets = [json.loads(l) for l in (folder / "targets.jsonl").read_text(encoding="utf-8").splitlines() if l]
        frames = [json.loads(l) for l in (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines() if l]
        raw = np.frombuffer((folder / "landmarks.bin").read_bytes(), dtype=np.float32).reshape(-1, RAW_FLOATS)
        if len(raw) != len(frames) and not (meta.get("source") in ("beam", "gazepointer") and len(raw) == 0):
            raise ValueError(f"{folder}: {len(frames)} frames listed but {len(raw)} landmark records")
        run = RunData(meta["kind"], meta, targets, frames, raw.copy(), folder)
        if (folder / SECOND_DIR / "meta.json").exists():
            run.second = RunData.load(folder / SECOND_DIR)
        return run


def new_run_folder(root: Path, kind: str) -> Path:
    d = root / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}"
    k = 1
    while d.exists():
        k += 1
        d = root / f"{datetime.now():%Y%m%d-%H%M%S}-{kind}-{k}"
    return d


def _now_ms(t0_ns: int) -> float:
    return (time.perf_counter_ns() - t0_ns) / 1e6


def _check(loop: TrackerLoop) -> None:
    if loop.error:
        raise RuntimeError(f"tracking stopped: {loop.error}")


FACE_STATUS = ("Face found. Press SPACE to start, Esc to stop.", "Looking for your face ... (Esc to stop)")


def wait_for_start(display: Display, loop: TrackerLoop, title: list[str], timeout_s: float | None = None, status_text: tuple[str, str] = FACE_STATUS) -> None:
    """Instruction screen with a live face indicator; Space starts, Esc aborts."""
    started = time.monotonic()
    while True:
        _check(loop)
        if hasattr(loop, "face_now"):
            face = loop.face_now()
        else:
            rec = loop.latest
            face = rec is not None and rec.face
        status = status_text[0] if face else status_text[1]
        display.message(title + ["", status])
        key = display.poll(60)
        if key == ESC:
            raise Aborted()
        if key == SPACE and face:
            return
        if timeout_s is not None and time.monotonic() - started > timeout_s:
            raise RuntimeError("no face found in the camera image")


def show_targets(
    display: Display,
    loop: TrackerLoop,
    targets: list[Target],
    timing: Timing,
    t0_ns: int,
    tag: dict | None = None,
    click: bool = False,
) -> list[dict]:
    """Show each target in turn and return when each appeared, sampled and ended.

    ``tag`` is copied into every target record (the head-move round, say). With
    ``click`` each dot stays until the user clicks or presses Space (after
    ``timing.click_min_s``), and the sampling window ends just before the click;
    otherwise each dot is timed: ``settle_s`` then ``sample_s``.
    """
    out = []
    loop.recording.set()
    display.fill(40)
    end = time.perf_counter() + timing.start_delay_s
    while time.perf_counter() < end:
        if display.poll(15) == ESC:
            raise Aborted()
    for t in targets:
        _check(loop)
        t_on = _now_ms(t0_ns)
        rec = {"i": t.i, "x": t.x, "y": t.y, "t_on_ms": round(t_on, 3)}
        if click:
            while True:
                el = (_now_ms(t0_ns) - t_on) / 1000.0
                ready = el >= timing.click_min_s
                display.target(t.x, t.y, min(1.0, el / timing.click_min_s), ready)
                key = display.poll(10)
                if key == ESC:
                    raise Aborted()
                if ready and key in (SPACE, CLICK):
                    break
                _check(loop)  # the dot can wait indefinitely; stop if tracking failed
            t_click = _now_ms(t0_ns)
            start, stop = timing.click_window_ms(t_on, t_click)
            rec.update({"t_sample_ms": round(start, 3), "t_sample_end_ms": round(stop, 3), "t_click_ms": round(t_click, 3)})
        else:
            t_sample = None
            total = timing.settle_s + timing.sample_s
            while True:
                el = (_now_ms(t0_ns) - t_on) / 1000.0
                if el >= total:
                    break
                sampling = el >= timing.settle_s
                if sampling and t_sample is None:
                    t_sample = _now_ms(t0_ns)
                display.target(t.x, t.y, min(1.0, el / timing.settle_s), sampling)
                if display.poll(10) == ESC:
                    raise Aborted()
            rec["t_sample_ms"] = round(t_sample if t_sample is not None else t_on + timing.settle_s * 1000, 3)
        rec["t_off_ms"] = round(_now_ms(t0_ns), 3)
        out.append({**rec, **(tag or {})})
    return out


def _ease(u: float) -> float:
    """Smoothstep: starts and ends at rest, so the eyes can follow the dot away and onto the stop."""
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


def show_glide(
    display: Display,
    loop: TrackerLoop,
    stops: list[Target],
    geom: ScreenGeometry,
    timing: Timing,
    t0_ns: int,
    tag: dict | None = None,
    start: tuple[float, float] | None = None,
) -> list[dict]:
    """Glide a dot through ``stops``, resting at each; return the target records.

    Each stop gives one record like a timed dot (``kind`` "stop"). Each redraw of a
    glide gives a short record (``kind`` "glide") whose sampling window is the time
    that drawing was on screen, moved later by ``timing.glide_lag_s``, so frames are
    labelled with where the dot was when the eyes saw it. Every record carries
    ``group``, the index of the stop it belongs to (the stop, and the glide that
    arrives at it), which the fit holds out together when it cross-validates.
    ``start`` is where the dot first rests before gliding (default: the first stop).
    """
    out: list[dict] = []
    extra = tag or {}
    loop.recording.set()
    lag_ms = timing.glide_lag_s * 1000.0
    step_ms = 1000.0 / timing.glide_hz
    here = start if start is not None else (stops[0].x, stops[0].y)
    # A first rest with a closing ring, so the eyes find the dot before it moves.
    t_on = _now_ms(t0_ns)
    while (el := (_now_ms(t0_ns) - t_on) / 1000.0) < timing.settle_s:
        display.target(here[0], here[1], el / timing.settle_s, False)
        if display.poll(10) == ESC:
            raise Aborted()
    for t in stops:
        _check(loop)
        h0, v0 = geom.to_deg(*here)
        h1, v1 = geom.to_deg(t.x, t.y)
        dist = math.hypot(h1 - h0, v1 - v0)
        dur_ms = 1000.0 * dist / timing.glide_deg_s if dist > 0.5 else 0.0
        g_on = _now_ms(t0_ns)
        drawn: tuple[float, float, float] | None = None  # (x, y, time) of the dot now on screen
        while True:
            now = _now_ms(t0_ns)
            el = now - g_on
            if drawn is not None and drawn[2] - g_on >= timing.glide_skip_s * 1000.0:
                out.append({"i": t.i, "x": round(drawn[0], 1), "y": round(drawn[1], 1), "t_on_ms": round(drawn[2], 3),
                            "t_sample_ms": round(drawn[2] + lag_ms, 3), "t_sample_end_ms": round(now + lag_ms, 3),
                            "t_off_ms": round(now, 3), "kind": "glide", "group": t.i, **extra})  # fmt: skip
            if el >= dur_ms:
                break
            s = _ease(el / dur_ms)
            x, y = here[0] + s * (t.x - here[0]), here[1] + s * (t.y - here[1])
            display.target(x, y, 1.0, True)
            drawn = (x, y, now)
            key = display.poll(max(1, int(step_ms - (_now_ms(t0_ns) - now))))
            if key == ESC:
                raise Aborted()
        t_on = _now_ms(t0_ns)
        rec = {"i": t.i, "x": t.x, "y": t.y, "t_on_ms": round(t_on, 3)}
        t_sample = None
        while (el := (_now_ms(t0_ns) - t_on) / 1000.0) < timing.stop_settle_s + timing.stop_sample_s:
            if t_sample is None and el >= timing.stop_settle_s:
                t_sample = _now_ms(t0_ns)
            display.target(t.x, t.y, 1.0, True)
            if display.poll(10) == ESC:
                raise Aborted()
        rec["t_sample_ms"] = round(t_sample if t_sample is not None else t_on + timing.stop_settle_s * 1000, 3)
        rec["t_off_ms"] = round(_now_ms(t0_ns), 3)
        out.append({**rec, "kind": "stop", "group": t.i, **extra})
        here = (t.x, t.y)
    return out


def flash_test(display: Display, loop: TrackerLoop, t0_ns: int, toggles: int = 8, period_s: float = 0.6) -> list[dict]:
    """Switch the screen between dark and light grey a few times (under 1 Hz).

    The webcam sees the face brighten; the delay from the switch to the first
    camera frame that shows it is display latency plus camera latency, which the
    capture-to-gaze timing cannot see. It is an upper bound on the camera's part.
    """
    loop.recording.set()
    events = []
    levels = (25, 200)
    display.fill(levels[0])
    end = time.perf_counter() + 1.5
    while time.perf_counter() < end:
        display.poll(15)
    for k in range(toggles):
        level = levels[(k + 1) % 2]
        display.fill(level)
        display.poll(1)
        events.append({"t_ms": round(_now_ms(t0_ns), 3), "level": level})
        end = time.perf_counter() + period_s
        while time.perf_counter() < end:
            if display.poll(10) == ESC:
                raise Aborted()
    display.fill(40)
    return events


def make_run(kind: str, loop: TrackerLoop, targets: list[dict], meta: dict, flash: list[dict] | None = None, second_camera_info: dict | None = None) -> RunData:
    with loop._lock:
        frames = [r.to_dict() for r in loop.frames]
        raw = np.frombuffer(bytes(loop.raw), dtype=np.float32).reshape(-1, RAW_FLOATS).copy()
        size = loop.size
    meta = dict(meta, kind=kind, format=FORMAT_VERSION, frames=len(frames), frame_size=list(size or (0, 0)))
    if flash is not None:
        meta["flash"] = flash
    assert (raw.shape[0] == len(frames) or meta.get("source") in ("beam", "gazepointer")) and RAW_BYTES == RAW_FLOATS * 4
    run = RunData(kind, meta, targets, frames, raw)
    partner = getattr(loop, "partner", None)
    if partner is not None:
        meta2 = dict(meta, camera=second_camera_info or {}, view="second camera")
        meta2.pop("flash", None)
        run.second = make_run(kind, partner, targets, meta2)
        run.meta["second_camera"] = second_camera_info or {}
    return run


class LiveSession:
    """Camera (or two), tracker thread(s) and window for one or more runs.

    With a second camera, each camera has its own tracker and thread; the two
    record together and stamp frames on the same clock. ``estimator`` is a
    GazeEstimator (first camera only), a DualEstimator (both), or None.
    """

    def __init__(self, cam: Camera, display: Display, estimator=None, tracker: FaceTracker | None = None,
                 cam2: Camera | None = None, tracker2: FaceTracker | None = None) -> None:  # fmt: skip
        self.cam = cam
        self.cam2 = cam2
        self.display = display
        self.estimator = estimator
        self.tracker = tracker
        self.tracker2 = tracker2
        self.loop: TrackerLoop | None = None
        self.t0_ns = 0
        self.camera_info: dict = {}
        self.camera2_info: dict | None = None

    def _start_loops(self, estimator) -> TrackerLoop:
        primary_est = estimator
        second_est = None
        if isinstance(estimator, DualEstimator):
            second_est = estimator.second_feed()
        self.loop = TrackerLoop(self.cam, self.tracker, self.t0_ns, primary_est)
        if self.cam2 is not None:
            self.loop.partner = TrackerLoop(self.cam2, self.tracker2, self.t0_ns, second_est, name="tracker2", recording=self.loop.recording)
            self.loop.partner.start()
        self.loop.start()
        return self.loop

    def __enter__(self) -> "LiveSession":
        self.camera_info = self.cam.start()
        if self.cam2 is not None:
            try:
                self.camera2_info = self.cam2.start()
            except Exception:
                self.cam.stop()
                raise
            self.tracker2 = self.tracker2 or FaceTracker()
        self.tracker = self.tracker or FaceTracker()
        self.t0_ns = time.perf_counter_ns()
        self._start_loops(self.estimator)
        self.display.open()
        return self

    def new_loop(self, estimator) -> TrackerLoop:
        """Fresh recording (and optionally a different estimator) on the same camera(s)."""
        assert self.loop is not None
        self.loop.stop()
        self.estimator = estimator
        self.t0_ns = time.perf_counter_ns()
        return self._start_loops(estimator)

    def __exit__(self, *exc) -> None:
        try:
            if self.loop:
                self.loop.stop()
        finally:
            self.display.close()
            for tr in (self.tracker, self.tracker2):
                if tr:
                    tr.close()
            self.cam.stop()
            if self.cam2 is not None:
                self.cam2.stop()
