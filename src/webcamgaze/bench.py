"""Gate W1: Face Landmarker runs at 30 fps or more on CPU.

Live mode measures three things separately, so a failure points at its cause:
  * cpu      - tracker time per frame; p95 must fit in a 30 fps frame (33.3 ms)
  * camera   - frames per second the webcam really delivers (low light often
               makes webcams halve their rate to lengthen exposure)
  * pipeline - unique frames tracked per second, end to end
Video mode (--video) tracks every frame of a file as fast as possible and so
measures CPU capacity alone, with no camera involved.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from webcamgaze.camera import Camera, CameraConfig
from webcamgaze.tracker import FaceTracker

FRAME_BUDGET_MS = 1000.0 / 30.0
FPS_TARGET = 29.5  # 30 fps nominal; webcams report 29.97 and timing jitters
FACE_RATIO_MIN = 0.95


def _pct(a: list[float], q: float) -> float:
    return round(float(np.percentile(a, q)), 2) if a else float("nan")


class _CpuMeter:
    def __init__(self) -> None:
        self.wall = time.perf_counter()
        self.proc = time.process_time()

    def read(self, ncpu: int) -> dict:
        dw = time.perf_counter() - self.wall
        dp = time.process_time() - self.proc
        return {
            "cores_busy": round(dp / dw, 2) if dw else 0.0,
            "pct_of_machine": round(100.0 * dp / (dw * ncpu), 1) if dw else 0.0,
        }


def bench_live(
    cfg: CameraConfig,
    seconds: float = 60.0,
    warmup: float = 5.0,
    preview: bool = False,
    on_second=None,
    camera: Camera | None = None,
) -> dict:
    import os

    cam = camera or Camera(cfg, mode="latest")
    info = cam.start()
    tracker = FaceTracker()
    infer_ms: list[float] = []
    age_ms: list[float] = []
    per_second: list[int] = []
    faces = 0
    processed = 0
    last_seq = -1
    last_t = -1
    t0_ns = None
    measuring = False
    delivered_at_start = 0
    cpu = None
    start = time.perf_counter()
    sec_mark = None
    sec_count = 0
    try:
        while True:
            now = time.perf_counter()
            if not measuring and now - start >= warmup:
                measuring = True
                measure_start = now
                delivered_at_start = cam.delivered
                cpu = _CpuMeter()
                sec_mark = now
            if measuring and now - measure_start >= seconds:
                break
            frame = cam.latest_after(last_seq, timeout=2.0)
            if frame is None:
                raise RuntimeError(cam.error or "no frame from camera for 2 s")
            if t0_ns is None:
                t0_ns = frame.t_ns
            t_ms = max((frame.t_ns - t0_ns) // 1_000_000, last_t + 1)
            last_t = t_ms
            last_seq = frame.seq
            a = time.perf_counter()
            res = tracker.process(frame.image, t_ms)
            b = time.perf_counter()
            if preview:
                img = frame.image.copy()
                if res.landmarks is not None:
                    h, w = img.shape[:2]
                    for x, y, _z in res.landmarks[468:478]:
                        cv2.circle(img, (int(x * w), int(y * h)), 1, (0, 255, 0), -1)
                cv2.imshow("WebCamGaze bench (q to stop)", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if not measuring:
                continue
            processed += 1
            sec_count += 1
            faces += res.landmarks is not None
            infer_ms.append((b - a) * 1000.0)
            age_ms.append((time.perf_counter_ns() - frame.t_ns) / 1e6)
            if b - sec_mark >= 1.0:
                per_second.append(sec_count)
                if on_second:
                    on_second(len(per_second), sec_count, res.landmarks is not None, infer_ms[-1])
                sec_count = 0
                sec_mark += 1.0
        duration = time.perf_counter() - measure_start
        cpu_use = cpu.read(os.cpu_count() or 1) if cpu else {}
        delivered = cam.delivered - delivered_at_start
    finally:
        tracker.close()
        cam.stop()
        if preview:
            cv2.destroyAllWindows()

    camera_fps = delivered / duration if duration else 0.0
    pipeline_fps = processed / duration if duration else 0.0
    face_ratio = faces / processed if processed else 0.0
    infer_p95 = _pct(infer_ms, 95)
    checks = {
        "cpu": infer_p95 <= FRAME_BUDGET_MS,
        "camera": camera_fps >= FPS_TARGET,
        "pipeline": pipeline_fps >= FPS_TARGET,
        "face_in_view": face_ratio >= FACE_RATIO_MIN,
    }
    return {
        "gate": "W1",
        "mode": "live",
        "pass": all(checks.values()),
        "checks": checks,
        "camera": info,
        "seconds": round(duration, 2),
        "camera_fps": round(camera_fps, 2),
        "pipeline_fps": round(pipeline_fps, 2),
        "pipeline_fps_per_second": {
            "min": min(per_second) if per_second else 0,
            "p5": _pct(per_second, 5),
            "median": _pct(per_second, 50),
        },
        "frames_not_tracked": max(0, delivered - processed),
        "face_ratio": round(face_ratio, 4),
        "tracker_ms": {"p50": _pct(infer_ms, 50), "p95": infer_p95, "max": _pct(infer_ms, 100)},
        "tracker_capacity_fps": round(1000.0 / _pct(infer_ms, 50), 1) if infer_ms else 0.0,
        "capture_to_result_ms": {"p50": _pct(age_ms, 50), "p95": _pct(age_ms, 95)},
        "cpu": cpu_use,
    }


def bench_video(path: str, max_frames: int | None = None) -> dict:
    import os

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(1000.0 / fps)))
    tracker = FaceTracker()
    infer_ms: list[float] = []
    faces = 0
    n = 0
    cpu = _CpuMeter()
    t_start = time.perf_counter()
    try:
        while max_frames is None or n < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            a = time.perf_counter()
            res = tracker.process(img, n * step)
            infer_ms.append((time.perf_counter() - a) * 1000.0)
            faces += res.landmarks is not None
            n += 1
    finally:
        tracker.close()
        cap.release()
    wall = time.perf_counter() - t_start
    p95 = _pct(infer_ms, 95)
    return {
        "gate": "W1",
        "mode": "video",
        "pass": bool(infer_ms) and p95 <= FRAME_BUDGET_MS,
        "checks": {"cpu": bool(infer_ms) and p95 <= FRAME_BUDGET_MS},
        "video": os.path.basename(path),
        "frames": n,
        "throughput_fps": round(n / wall, 1) if wall else 0.0,
        "face_ratio": round(faces / n, 4) if n else 0.0,
        "tracker_ms": {"p50": _pct(infer_ms, 50), "p95": p95, "max": _pct(infer_ms, 100)},
        "cpu": cpu.read(os.cpu_count() or 1),
    }
