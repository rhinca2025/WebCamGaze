"""Command line: wcg <command>  (or python -m webcamgaze <command>).

Phase 0 commands
  info      machine facts and camera names
  cameras   which camera index opens, and the frame rate each mode really gives
  bench     gate W1: tracker at 30 fps or more on CPU
  record    record a session for gate W2 (10 minutes by default)
  verify    gate W2: replay a session twice and compare with the live run
  phase0    all of the above in order, with one summary to send back
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path


def _camera_args(p: argparse.ArgumentParser) -> None:
    from webcamgaze.camera import default_backend

    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--backend", default=default_backend(), choices=["msmf", "dshow", "v4l2", "any"])
    p.add_argument("--fourcc", default="MJPG", help="pixel format to ask for; '' to leave the default")


def _cfg(a):
    from webcamgaze.camera import CameraConfig

    return CameraConfig(a.camera, a.width, a.height, a.fps, a.backend, a.fourcc)


def _save(result: dict, name: str, out: str | None) -> Path:
    from webcamgaze.paths import results_dir

    path = Path(out) if out else results_dir() / f"{name}-{datetime.now():%Y%m%d-%H%M%S}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def cmd_info(a) -> int:
    from webcamgaze import sysinfo

    print(json.dumps(sysinfo.collect(), indent=2))
    return 0


def cmd_cameras(a) -> int:
    from webcamgaze import sysinfo
    from webcamgaze.camera import CameraConfig, measure_mode

    names = sysinfo.camera_names()
    if names:
        print("Windows lists these cameras (order may differ from the index):")
        for n in names:
            print(f"  - {n}")
    modes = [tuple(int(v) for v in m.split("x")) for m in a.modes.split(",")]
    found = []
    for idx in range(a.max_index + 1):
        first = measure_mode(CameraConfig(idx, *modes[0], a.fps, a.backend, a.fourcc), frames=10)
        if "error" in first:
            continue
        print(f"\nCamera index {idx}:")
        entry = {"index": idx, "modes": []}
        for w, h in modes:
            info = measure_mode(CameraConfig(idx, w, h, a.fps, a.backend, a.fourcc))
            entry["modes"].append(info)
            if "error" in info:
                print(f"  {w}x{h}: {info['error']}")
            else:
                print(
                    f"  asked {w}x{h}@{a.fps} {a.fourcc or 'default'}: got {info['width']}x{info['height']} "
                    f"{info['fourcc']}, measured {info['measured_fps']} fps"
                )
        found.append(entry)
    if not found:
        print("No camera opened. Close other apps using the camera, or try --backend dshow.")
        return 1
    path = _save({"names": names, "cameras": found}, "cameras", a.out)
    print(f"\nSaved {path}")
    return 0


def run_bench(a) -> dict:
    from webcamgaze.bench import bench_live, bench_video

    if a.video:
        print(f"Tracking every frame of {a.video} ...")
        return bench_video(a.video)

    def tick(sec, n, face, ms):
        print(f"  {sec:3d}s  {n:3d} frames tracked  face={'yes' if face else 'NO '}  tracker {ms:5.1f} ms", flush=True)

    print(f"Benchmark: {a.seconds:.0f} s after a {a.warmup:.0f} s warm-up. Sit as you normally would, facing the screen.")
    return bench_live(_cfg(a), seconds=a.seconds, warmup=a.warmup, preview=a.preview, on_second=tick)


def print_bench(r: dict) -> None:
    print(f"\nW1 {_verdict(r['pass'])}")
    for k, v in r["checks"].items():
        print(f"  {k:13s} {_verdict(v)}")
    if r["mode"] == "live":
        c = r["camera"]
        print(f"  camera        {c['width']}x{c['height']} {c['fourcc']} via {c['backend']}: {r['camera_fps']} fps delivered")
        print(f"  pipeline      {r['pipeline_fps']} fps tracked (worst second {r['pipeline_fps_per_second']['min']})")
        print(f"  face in view  {r['face_ratio'] * 100:.1f}% of frames")
    else:
        print(f"  throughput    {r['throughput_fps']} fps over {r['frames']} frames")
    t = r["tracker_ms"]
    print(f"  tracker       p50 {t['p50']} ms, p95 {t['p95']} ms (budget 33.3 ms)")
    print(f"  cpu           {r['cpu'].get('pct_of_machine')}% of the machine")
    if r["mode"] == "live" and not r["checks"]["camera"]:
        print("  The camera itself delivered under 30 fps. More light on your face usually fixes this,")
        print("  because webcams slow down to expose longer in dim rooms. `wcg cameras` shows each mode's rate.")


def cmd_bench(a) -> int:
    r = run_bench(a)
    print_bench(r)
    print(f"Saved {_save(r, 'w1-bench', a.out)}")
    return 0 if r["pass"] else 2


def _resolve_session(arg: str | None) -> Path:
    from webcamgaze.paths import sessions_dir

    if arg and arg != "latest":
        return Path(arg)
    sessions = sorted(p for p in sessions_dir().iterdir() if (p / "meta.json").exists())
    if not sessions:
        raise SystemExit("No recorded session found. Run `wcg record` first.")
    return sessions[-1]


def run_record(a) -> Path:
    from webcamgaze.paths import sessions_dir
    from webcamgaze.session import new_session_dir, record

    root = Path(a.out) if a.out else sessions_dir()
    root.mkdir(parents=True, exist_ok=True)
    d = new_session_dir(root)
    seconds = a.minutes * 60

    def tick(sec, frames, dropped, backlog, faces):
        if sec % 10 == 0:
            print(f"  {sec:4d}s / {seconds:.0f}s  frames {frames}  dropped {dropped}  backlog {backlog}  face {faces}", flush=True)

    print(f"Recording {a.minutes:g} min to {d}")
    print("Use the PC normally while facing the screen: read, look around the screen, glance away now and then.")
    meta = record(_cfg(a), d, seconds=seconds, codec=a.codec, quality=a.quality, on_second=tick)
    print(
        f"Recorded {meta['frames']} frames in {meta['seconds']} s ({meta['recorded_fps']} fps), "
        f"{meta['frames_dropped']} dropped, {meta['bytes'] / 1e9:.2f} GB"
    )
    return d


def cmd_record(a) -> int:
    run_record(a)
    return 0


def run_verify(session: Path, runs: int) -> dict:
    from webcamgaze.session import verify

    def prog(run, n, total):
        print(f"  replay {run}/{runs}: frame {n}/{total}", flush=True)

    print(f"Replaying {session} {runs} times ...")
    return verify(session, runs=runs, on_progress=prog)


def print_verify(r: dict) -> None:
    print(f"\nW2 {_verdict(r['pass'])}  ({r['frames']} frames, {r['seconds']} s, {r['codec']}, {r['gigabytes']} GB)")
    for k, v in r["checks"].items():
        print(f"  {k:19s} {_verdict(v)}")
    for i, run in enumerate(r["runs"], 1):
        print(
            f"  run {i}: frames {run['frames_identical']}/{run['frames']}, packets {run['packets_identical']}, "
            f"landmarks {run['landmarks_identical']}, max diff {run['max_landmark_diff']:.3g}, {run['wall_seconds']} s"
        )


def cmd_verify(a) -> int:
    r = run_verify(_resolve_session(a.session), a.runs)
    print_verify(r)
    print(f"Saved {_save(r, 'w2-verify', a.out)}")
    return 0 if r["pass"] else 2


def cmd_phase0(a) -> int:
    from webcamgaze import sysinfo

    started = time.time()
    system = sysinfo.collect()
    print(json.dumps(system, indent=2))
    a.video = None
    w1 = run_bench(a)
    print_bench(w1)
    session = run_record(a)
    w2 = run_verify(session, a.runs)
    print_verify(w2)
    summary = {"phase": 0, "system": system, "w1": w1, "w2": w2, "minutes_total": round((time.time() - started) / 60, 1)}
    path = _save(summary, "phase0", a.summary)
    print("\n================ Phase 0 summary (send this back) ================")
    print(compact_summary(summary))
    print("==================================================================")
    print(f"Full results: {path}")
    return 0 if (w1["pass"] and w2["pass"]) else 2


def compact_summary(s: dict) -> str:
    sy, w1, w2 = s["system"], s["w1"], s["w2"]
    c = w1["camera"]
    lines = [
        f"webcamgaze {sy['webcamgaze']} | {sy['os']} | Python {sy['python']} | mediapipe {sy['mediapipe']} | opencv {sy['opencv']}",
        f"CPU: {sy['cpu']} ({sy['logical_cpus']} logical)",
        f"Cameras: {', '.join(sy['cameras']) or 'not listed'}",
        f"W1 {_verdict(w1['pass'])}: {c['width']}x{c['height']} {c['fourcc']} {c['backend']} | camera {w1['camera_fps']} fps | "
        f"tracked {w1['pipeline_fps']} fps (worst s {w1['pipeline_fps_per_second']['min']}) | "
        f"tracker p50/p95 {w1['tracker_ms']['p50']}/{w1['tracker_ms']['p95']} ms | face {w1['face_ratio'] * 100:.1f}% | "
        f"cpu {w1['cpu'].get('pct_of_machine')}% | checks {w1['checks']}",
        f"W2 {_verdict(w2['pass'])}: {w2['frames']} frames, {w2['seconds']} s, {w2['recorded_fps']} fps, dropped {w2['frames_dropped']}, "
        f"face {w2['frames_with_face']} | checks {w2['checks']}",
    ]
    for i, run in enumerate(w2["runs"], 1):
        lines.append(
            f"  replay {i}: frames {run['frames_identical']} packets {run['packets_identical']} landmarks {run['landmarks_identical']} "
            f"maxdiff {run['max_landmark_diff']:.3g} first_mismatch {run['first_mismatch_idx']}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wcg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="machine facts and camera names").set_defaults(func=cmd_info)

    c = sub.add_parser("cameras", help="probe camera indices and modes")
    _camera_args(c)
    c.add_argument("--max-index", type=int, default=3)
    c.add_argument("--modes", default="640x480,1280x720,1920x1080")
    c.add_argument("--out")
    c.set_defaults(func=cmd_cameras)

    b = sub.add_parser("bench", help="gate W1")
    _camera_args(b)
    b.add_argument("--seconds", type=float, default=60)
    b.add_argument("--warmup", type=float, default=5)
    b.add_argument("--preview", action="store_true", help="show the camera with iris points (costs some fps)")
    b.add_argument("--video", help="benchmark a video file instead of the camera (CPU only)")
    b.add_argument("--out")
    b.set_defaults(func=cmd_bench)

    r = sub.add_parser("record", help="record a session for gate W2")
    _camera_args(r)
    r.add_argument("--minutes", type=float, default=10)
    r.add_argument("--codec", default="jpg", choices=["jpg", "png"])
    r.add_argument("--quality", type=int, default=95)
    r.add_argument("--out", help="folder to put the session folder in")
    r.set_defaults(func=cmd_record)

    v = sub.add_parser("verify", help="gate W2")
    v.add_argument("session", nargs="?", default="latest", help="session folder, or 'latest'")
    v.add_argument("--runs", type=int, default=2)
    v.add_argument("--out")
    v.set_defaults(func=cmd_verify)

    z = sub.add_parser("phase0", help="run W1 and W2 end to end")
    _camera_args(z)
    z.add_argument("--seconds", type=float, default=60, help="W1 benchmark length")
    z.add_argument("--warmup", type=float, default=5)
    z.add_argument("--preview", action="store_true")
    z.add_argument("--minutes", type=float, default=10, help="W2 recording length")
    z.add_argument("--codec", default="jpg", choices=["jpg", "png"])
    z.add_argument("--quality", type=int, default=95)
    z.add_argument("--runs", type=int, default=2)
    z.add_argument("--out", help="folder to put the session folder in")
    z.add_argument("--summary", help="where to write the summary JSON")
    z.set_defaults(func=cmd_phase0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
