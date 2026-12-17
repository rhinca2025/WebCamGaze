"""Where do frames go? Frame rate of one or two cameras under rising load.

Each step opens the cameras afresh and counts the frames they deliver for a
few seconds: each camera alone, both together, both with face tracking, both
with tracking and a still full-screen window, and both with tracking and the
calibration dots drawn as a calibration draws them. Each step that loses
frames against the one before it names a cause: together means the USB link
or the camera driver, tracking means the processor, a still window means
having a full-screen window open, and the dots mean redrawing it.
"""

from __future__ import annotations

import os
import threading
import time

from webcamgaze.bench import _CpuMeter
from webcamgaze.camera import Camera, CameraConfig


def _measure(cams: list, seconds: float, warmup: float, trackers: list | None = None, display=None, moving: bool = True) -> dict:
    infos = [c.start() for c in cams]
    stop = threading.Event()
    track_ms: list[list[float]] = [[] for _ in cams]

    def track(k: int) -> None:
        seq = -1
        while not stop.is_set():
            f = cams[k].latest_after(seq, timeout=0.5)
            if f is None:
                continue
            seq = f.seq
            t = time.perf_counter()
            trackers[k].process(f.image, int(f.t_ns // 1_000_000))
            track_ms[k].append((time.perf_counter() - t) * 1000)

    threads = []
    try:
        if trackers:
            threads = [threading.Thread(target=track, args=(k,), daemon=True) for k in range(len(cams))]
            for t in threads:
                t.start()
        if display is not None:
            display.open()
        start = time.perf_counter()
        base = None
        cpu = None
        n = 0
        while True:
            now = time.perf_counter()
            if base is None and now - start >= warmup:
                base = [c.delivered for c in cams]
                cpu = _CpuMeter()
                t_base = now
                for m in track_ms:
                    m.clear()
            if base is not None and now - t_base >= seconds:
                break
            if display is not None:
                if moving:
                    # As in a timed calibration: a new dot every 2 s, ring shrinking for 1 s, then still.
                    el = now - start
                    k = int(el // 2.0)
                    x = display.w * (0.1 + 0.8 * ((k * 0.37) % 1.0))
                    y = display.h * (0.2 + 0.6 * ((k * 0.61) % 1.0))
                    phase = el - 2.0 * k
                    display.target(x, y, min(1.0, phase), phase >= 1.0)
                elif n == 0:
                    display.target(display.w / 2, display.h / 2, 1.0, True)
                display.poll(10)
                n += 1
            else:
                time.sleep(0.05)
            for c in cams:
                if c.error:
                    raise RuntimeError(c.error)
        dur = time.perf_counter() - t_base
        out = {"fps": [round((c.delivered - b) / dur, 1) for c, b in zip(cams, base)], "cpu": cpu.read(os.cpu_count() or 1)}
        if trackers:
            out["tracker_ms_p50"] = [round(sorted(m)[len(m) // 2], 1) if m else None for m in track_ms]
        out["formats"] = [f"{i.get('width')}x{i.get('height')} {i.get('fourcc')} {i.get('backend')}" for i in infos]
        return out
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=2)
        if display is not None:
            display.close()
        for c in cams:
            c.stop()


def capture_test(cfgs: list[CameraConfig], seconds: float = 8.0, warmup: float = 2.0, display_factory=None,
                 make_camera=None, make_tracker=None, on_step=None) -> dict:  # fmt: skip
    """Runs the steps in order and returns each one's frame rates."""
    make_camera = make_camera or (lambda cfg: Camera(cfg, mode="latest"))
    if make_tracker is None:
        from webcamgaze.tracker import FaceTracker

        make_tracker = FaceTracker
    # (name, camera positions, tracking, window: None, "still" or "dots")
    steps: list[tuple[str, list[int], bool, str | None]] = [(f"camera {c.index} alone", [k], False, None) for k, c in enumerate(cfgs)]
    both = list(range(len(cfgs)))
    if len(cfgs) > 1:
        steps.append(("both together", both, False, None))
    label = "both" if len(cfgs) > 1 else f"camera {cfgs[0].index}"
    steps.append((f"{label} + face tracking", both, True, None))
    if display_factory is not None:
        steps.append((f"{label} + tracking + still window", both, True, "still"))
        steps.append((f"{label} + tracking + calibration dots", both, True, "dots"))
    results = []
    for name, idx, with_tracking, window in steps:
        if on_step:
            on_step(name)
        trackers = [make_tracker() for _ in idx] if with_tracking else None
        try:
            r = _measure([make_camera(cfgs[k]) for k in idx], seconds, warmup, trackers,
                         display_factory() if window else None, moving=window == "dots")  # fmt: skip
        except Exception as e:  # noqa: BLE001 - one failing step should not hide the others
            r = {"error": str(e)}
        finally:
            for t in trackers or []:
                t.close()
        results.append({"step": name, "cameras": [cfgs[k].index for k in idx], **r})
    return {"steps": results, "verdict": verdict(results, len(cfgs), want_fps={c.index: c.fps for c in cfgs})}


CAUSES = {
    "together": "running both cameras at once (the USB link or the camera drivers)",
    "tracking": "face tracking (the processor)",
    "still window": "having the full-screen window open",
    "calibration dots": "redrawing the dots",
    "full-screen window": "the full-screen window",
}


def _cause(step: str) -> str:
    for key, cause in CAUSES.items():
        if step.endswith(key):
            return cause
    return step


def verdict(results: list[dict], n_cams: int, drop: float = 0.85, want_fps: dict | None = None) -> str:
    """Each step that loses more than 15% of the frames of the step before it, worst first.

    A camera that is already slow on its own (below ``drop`` of the rate asked
    for) is named first, since the later steps cannot show anything about it.
    """
    alone = {}
    for r in results[:n_cams]:
        if "fps" in r:
            alone[r["cameras"][0]] = r["fps"][0]
    if len(alone) < n_cams:
        return "A camera did not deliver frames on its own; check it with wcg cameras."
    slow = [f"camera {i} gives only {f:g} fps on its own, not {want_fps[i]}" for i, f in alone.items()
            if want_fps and i in want_fps and f < drop * want_fps[i]]  # fmt: skip
    rest = _losses(results, n_cams, alone, drop)
    if slow:
        head = "; ".join(slow)
        head = head[0].upper() + head[1:] + " (try another format, size or backend for it)."
        return head if rest.startswith("No step") else f"{head} {rest}"
    return rest


def _losses(results: list[dict], n_cams: int, alone: dict, drop: float) -> str:
    prev = alone
    losses = []
    for r in results[n_cams:]:
        if "fps" not in r:
            return f"The step '{r['step']}' failed: {r.get('error')}"
        now = dict(zip(r["cameras"], r["fps"]))
        ratio = min(now[i] / prev[i] if prev[i] > 0 else 1.0 for i in now)
        if ratio < drop:
            losses.append((ratio, r["step"]))
        prev = now
    if not losses:
        return "No step lost more than 15% of frames."
    losses.sort()
    parts = [f"{_cause(step)} costs {round(100 * (1 - ratio))}% of the frames" for ratio, step in losses]
    parts[0] = parts[0][0].upper() + parts[0][1:]
    return "; ".join(parts) + "."
