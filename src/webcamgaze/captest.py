"""Where do frames go? Frame rate of one or two cameras under rising load.

Each step opens the cameras afresh and counts the frames they deliver for a
few seconds: each camera alone, both together, both with face tracking, and
both with tracking and the full-screen window that a calibration draws. The
step where the rate drops tells the cause: together means the USB link or the
camera driver, tracking means the processor, the window means drawing.
"""

from __future__ import annotations

import os
import threading
import time

from webcamgaze.bench import _CpuMeter
from webcamgaze.camera import Camera, CameraConfig


def _measure(cams: list, seconds: float, warmup: float, trackers: list | None = None, display=None) -> dict:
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
                x = (n * 37) % display.w
                display.target(x, display.h / 2, (n % 30) / 30, False)
                display.poll(15)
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
        out["formats"] = [f"{i.get('width')}x{i.get('height')} {i.get('fourcc')}" for i in infos]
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
    steps: list[tuple[str, list[int], bool, bool]] = [(f"camera {c.index} alone", [k], False, False) for k, c in enumerate(cfgs)]
    both = list(range(len(cfgs)))
    if len(cfgs) > 1:
        steps.append(("both together", both, False, False))
    label = "both" if len(cfgs) > 1 else f"camera {cfgs[0].index}"
    steps.append((f"{label} + face tracking", both, True, False))
    if display_factory is not None:
        steps.append((f"{label} + tracking + full-screen window", both, True, True))
    results = []
    for name, idx, with_tracking, with_window in steps:
        if on_step:
            on_step(name)
        trackers = [make_tracker() for _ in idx] if with_tracking else None
        try:
            r = _measure([make_camera(cfgs[k]) for k in idx], seconds, warmup, trackers, display_factory() if with_window else None)
        except Exception as e:  # noqa: BLE001 - one failing step should not hide the others
            r = {"error": str(e)}
        finally:
            for t in trackers or []:
                t.close()
        results.append({"step": name, "cameras": [cfgs[k].index for k in idx], **r})
    return {"steps": results, "verdict": verdict(results, len(cfgs))}


def verdict(results: list[dict], n_cams: int, drop: float = 0.85) -> str:
    """Where the rate first falls below ``drop`` of each camera's rate alone."""
    alone = {}
    for r in results[:n_cams]:
        if "fps" in r:
            alone[r["cameras"][0]] = r["fps"][0]
    if len(alone) < n_cams:
        return "A camera did not deliver frames on its own; check it with wcg cameras."
    for r in results[n_cams:]:
        if "fps" not in r:
            return f"The step '{r['step']}' failed: {r.get('error')}"
        low = [i for i, f in zip(r["cameras"], r["fps"]) if f < drop * alone[i]]
        if low:
            if "window" in r["step"]:
                return "Frames drop when the full-screen window is drawn: drawing is the bottleneck."
            if "tracking" in r["step"]:
                return "Frames drop once face tracking runs: the processor is the bottleneck."
            return "Frames drop as soon as both cameras run, before any tracking: the USB link or the camera drivers are the bottleneck."
    return "No step lost more than 15% of frames."
