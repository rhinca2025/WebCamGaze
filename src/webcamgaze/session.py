"""Gate W2: record a session and replay it identically.

A session folder holds:
  meta.json      settings, machine facts, counts and digests
  frames.bin     every tracked frame, each as [u32 length][encoded image]
  frames.jsonl   per frame: idx, t (ms), camera seq, offset, length, sha256
  packets.jsonl  the gaze packet produced live for each frame (canonical JSON)
  landmarks.bin  raw tracker output per frame (face flag, 478x3 landmarks, 4x4 matrix)

Why replay is exact: the tracker never sees the raw camera frame. Each frame is
encoded, decoded again, and the decoded image is what gets tracked, hashed and
stored. Replay decodes the same bytes, gets the same pixels, and feeds them to
the same model in VIDEO mode with the same timestamps. JPEG (default, quality
95) keeps a 10-minute 720p session to a few GB; PNG is lossless against the
camera but about 8 times larger.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from webcamgaze import sysinfo
from webcamgaze.camera import Camera, CameraConfig
from webcamgaze.model import MODEL_SHA256
from webcamgaze.packet import GazePacket, StreamDigest, make_packet
from webcamgaze.sources import adapter_trace_digest
from webcamgaze.tracker import RAW_BYTES, FaceTracker

FORMAT_VERSION = 1
GATE_SECONDS = 600
CODECS = {
    "jpg": (".jpg", lambda q: [cv2.IMWRITE_JPEG_QUALITY, q]),
    "png": (".png", lambda q: [cv2.IMWRITE_PNG_COMPRESSION, 1]),
}
BYTES_PER_PIXEL_ESTIMATE = {"jpg": 0.3, "png": 2.0}


def image_sha256(img: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{img.shape}|{img.dtype}".encode())
    h.update(np.ascontiguousarray(img).tobytes())
    return h.hexdigest()


def _encode_decode(img: np.ndarray, codec: str, quality: int) -> tuple[bytes, np.ndarray]:
    ext, params = CODECS[codec]
    ok, buf = cv2.imencode(ext, img, params(quality))
    if not ok:
        raise RuntimeError(f"{codec} encode failed")
    data = buf.tobytes()
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return data, decoded


def estimate_bytes(width: int, height: int, fps: float, seconds: float, codec: str) -> int:
    return int(width * height * BYTES_PER_PIXEL_ESTIMATE[codec] * fps * seconds)


def new_session_dir(root: Path) -> Path:
    d = root / datetime.now().strftime("%Y%m%d-%H%M%S")
    d.mkdir(parents=True, exist_ok=False)
    return d


def record(
    cfg: CameraConfig,
    out_dir: Path,
    seconds: float = GATE_SECONDS,
    codec: str = "jpg",
    quality: int = 95,
    warmup: float = 3.0,
    workers: int | None = None,
    on_second=None,
    camera: Camera | None = None,
) -> dict:
    """Record a live session into out_dir and return its meta dict."""
    if codec not in CODECS:
        raise ValueError(f"codec must be one of {sorted(CODECS)}")
    need = estimate_bytes(cfg.width, cfg.height, cfg.fps, seconds, codec)
    free = shutil.disk_usage(out_dir).free
    if free < need * 1.2:
        raise RuntimeError(
            f"About {need / 1e9:.1f} GB needed for this recording, {free / 1e9:.1f} GB free at {out_dir}. "
            "Free some space, record somewhere else with --out, or lower --width/--height."
        )
    workers = workers or (4 if codec == "png" else 2)
    cam = camera or Camera(cfg, mode="queue", queue_size=int(cfg.fps * 4))
    cam_info = cam.start()
    tracker = FaceTracker()
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="encode")
    pending: deque[tuple[object, Future]] = deque()

    f_frames = open(out_dir / "frames.bin", "wb")
    f_index = open(out_dir / "frames.jsonl", "w", encoding="utf-8", newline="\n")
    f_packets = open(out_dir / "packets.jsonl", "w", encoding="utf-8", newline="\n")
    f_raw = open(out_dir / "landmarks.bin", "wb")
    packets_digest = StreamDigest()
    raw_digest = hashlib.sha256()
    frames_digest = hashlib.sha256()
    offset = 0
    idx = 0
    faces = 0
    last_t = -1
    t0_ns = None
    tracker_ms: list[float] = []
    started = time.perf_counter()
    recording = False
    dropped_at_start = 0
    last_report = None
    stop = False
    max_backlog = 0

    def handle(frame, fut: Future) -> None:
        nonlocal offset, idx, faces, last_t, t0_ns
        data, img = fut.result()
        if t0_ns is None:
            t0_ns = frame.t_ns
        t_ms = max((frame.t_ns - t0_ns) // 1_000_000, last_t + 1)
        last_t = t_ms
        a = time.perf_counter()
        res = tracker.process(img, t_ms)
        tracker_ms.append((time.perf_counter() - a) * 1000.0)
        pkt = make_packet(idx, t_ms, res.landmarks, res.matrix, img.shape[1], img.shape[0])
        line = pkt.encode()
        raw = res.raw_record()
        sha = image_sha256(img)
        f_frames.write(struct.pack("<I", len(data)))
        f_frames.write(data)
        f_index.write(
            json.dumps(
                {"idx": idx, "t": t_ms, "seq": frame.seq, "off": offset, "len": len(data), "sha256": sha},
                separators=(",", ":"),
            )
            + "\n"
        )
        f_packets.write(line + "\n")
        f_raw.write(raw)
        packets_digest.add(line)
        raw_digest.update(raw)
        frames_digest.update(sha.encode())
        offset += 4 + len(data)
        faces += res.landmarks is not None
        idx += 1

    try:
        while not stop:
            frame = cam.next(timeout=2.0)
            if frame is None:
                raise RuntimeError(cam.error or "no frame from camera for 2 s")
            now = time.perf_counter()
            if not recording:
                if now - started < warmup:
                    continue
                recording = True
                dropped_at_start = cam.dropped
                rec_start = now
                last_report = now
            if now - rec_start >= seconds:
                stop = True
            else:
                pending.append((frame, pool.submit(_encode_decode, frame.image, codec, quality)))
            # Track in order; wait on the head only when work piles up or we are stopping.
            while pending and (pending[0][1].done() or len(pending) > workers * 2 or stop):
                f, fut = pending.popleft()
                handle(f, fut)
            max_backlog = max(max_backlog, cam.backlog())
            if on_second and now - last_report >= 1.0:
                last_report += 1.0
                on_second(int(now - rec_start), idx, cam.dropped - dropped_at_start, cam.backlog(), faces)
        duration = time.perf_counter() - rec_start
    finally:
        pool.shutdown(wait=True)
        cam.stop()
        # Files first: MediaPipe logs when it shuts down, and on Windows a stale
        # stderr handle inside it can land in a file that is still open.
        for f in (f_frames, f_index, f_packets, f_raw):
            f.close()
        tracker.close()

    meta = {
        "format": FORMAT_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "system": sysinfo.collect(),
        "camera": cam_info,
        "codec": codec,
        "quality": quality if codec == "jpg" else None,
        "model_sha256": MODEL_SHA256,
        "seconds": round(duration, 2),
        "frames": idx,
        "frames_with_face": faces,
        "frames_dropped": cam.dropped - dropped_at_start,
        "max_camera_backlog": max_backlog,
        "recorded_fps": round(idx / duration, 2) if duration else 0.0,
        "tracker_ms_p95": round(float(np.percentile(tracker_ms, 95)), 2) if tracker_ms else None,
        "bytes": offset,
        "digests": {
            "packets": packets_digest.hexdigest(),
            "landmarks": raw_digest.hexdigest(),
            "frames": frames_digest.hexdigest(),
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _read_index(d: Path) -> list[dict]:
    with open(d / "frames.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_packets(d: Path) -> list[str]:
    with open(d / "packets.jsonl", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


def replay_once(d: Path, on_progress=None) -> dict:
    """Re-run the tracker over a recorded session and compare against what was recorded live."""
    index = _read_index(d)
    live_packets = _read_packets(d)
    if len(index) != len(live_packets):
        raise RuntimeError("frames.jsonl and packets.jsonl differ in length")
    tracker = FaceTracker()
    digest = StreamDigest()
    raw_digest = hashlib.sha256()
    frames_ok = packets_ok = raw_ok = 0
    first_mismatch = None
    max_landmark_diff = 0.0
    replayed: list[GazePacket] = []
    try:
        with open(d / "frames.bin", "rb") as fb, open(d / "landmarks.bin", "rb") as fr:
            for n, rec in enumerate(index):
                fb.seek(rec["off"])
                (length,) = struct.unpack("<I", fb.read(4))
                data = fb.read(length)
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image_sha256(img) == rec["sha256"]:
                    frames_ok += 1
                res = tracker.process(img, rec["t"])
                pkt = make_packet(rec["idx"], rec["t"], res.landmarks, res.matrix, img.shape[1], img.shape[0])
                line = pkt.encode()
                digest.add(line)
                replayed.append(pkt)
                raw = res.raw_record()
                raw_digest.update(raw)
                live_raw = fr.read(RAW_BYTES)
                same_packet = line == live_packets[n]
                same_raw = raw == live_raw
                packets_ok += same_packet
                raw_ok += same_raw
                if not same_raw:
                    a = np.frombuffer(raw, np.float32)
                    b = np.frombuffer(live_raw, np.float32)
                    if a[0] == b[0] == 1.0:
                        max_landmark_diff = max(max_landmark_diff, float(np.max(np.abs(a - b))))
                    if first_mismatch is None:
                        first_mismatch = rec["idx"]
                if on_progress and n % 300 == 0:
                    on_progress(n, len(index))
    finally:
        tracker.close()
    trace, ticks = adapter_trace_digest(replayed)
    return {
        "frames": len(index),
        "frames_identical": frames_ok,
        "packets_identical": packets_ok,
        "landmarks_identical": raw_ok,
        "first_mismatch_idx": first_mismatch,
        "max_landmark_diff": max_landmark_diff,
        "packets_digest": digest.hexdigest(),
        "landmarks_digest": raw_digest.hexdigest(),
        "adapter_trace_digest": trace,
        "adapter_ticks": ticks,
    }


def verify(d: Path, runs: int = 2, on_progress=None) -> dict:
    """Gate W2: replay the session `runs` times and check every result matches the live recording."""
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    live_trace, _ = adapter_trace_digest([GazePacket.from_dict(json.loads(p)) for p in _read_packets(d)])
    results = []
    for r in range(runs):
        t = time.perf_counter()
        res = replay_once(d, on_progress=(lambda n, total, r=r: on_progress(r + 1, n, total)) if on_progress else None)
        res["wall_seconds"] = round(time.perf_counter() - t, 1)
        results.append(res)
    first = results[0]
    n = first["frames"]
    checks = {
        "long_enough": meta["seconds"] >= GATE_SECONDS - 1,
        "frames_identical": all(r["frames_identical"] == n for r in results),
        "matches_live": all(r["packets_identical"] == n and r["landmarks_identical"] == n for r in results),
        "replays_agree": len({(r["packets_digest"], r["landmarks_digest"]) for r in results}) == 1,
        "adapter_identical": all(r["adapter_trace_digest"] == live_trace for r in results),
        "digests_match_meta": first["packets_digest"] == meta["digests"]["packets"]
        and first["landmarks_digest"] == meta["digests"]["landmarks"],
    }
    return {
        "gate": "W2",
        "pass": all(checks.values()),
        "checks": checks,
        "session": d.name,
        "seconds": meta["seconds"],
        "frames": n,
        "frames_with_face": meta["frames_with_face"],
        "frames_dropped": meta["frames_dropped"],
        "recorded_fps": meta["recorded_fps"],
        "codec": meta["codec"],
        "gigabytes": round(meta["bytes"] / 1e9, 2),
        "runs": results,
    }
