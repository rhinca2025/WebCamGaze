"""Command line: wcg <command>  (or python -m webcamgaze <command>).

Phase 0 commands
  info      machine facts and camera names
  cameras   which camera index opens, and the frame rate each mode really gives
  bench     gate W1: tracker at 30 fps or more on CPU
  record    record a session for gate W2 (10 minutes by default)
  verify    gate W2: replay a session twice and compare with the live run
  phase0    all of the above in order, with one summary to send back

Phase 1 commands
  calibrate  28-dot calibration, then a 21-dot accuracy check (gates W3, W4, W5)
  validate   accuracy check only, with the saved calibration
  phase1     calibrate, check, wait 15 minutes, check again (adds W6), one summary
  try        full-screen view of the live gaze point
  refit      fit and score again from saved runs, offline

Beam Eye Tracker (optional; Eyeware's app and SDK are installed separately)
  beam        the same 21-dot check scored on Beam's gaze point, wait, check again (W3, W4, W6)
  beam-score  score saved Beam runs again, offline

GazePointer (optional; the free GazePointer app is installed separately)
  gazepointer        the same 21-dot check scored on GazePointer's gaze point (W3, W4, W6)
  gazepointer-score  score saved GazePointer runs again, offline
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path


def _camera_args(p: argparse.ArgumentParser) -> None:
    from webcamgaze.camera import default_backend

    # None means "not given": filled from CAMERA_DEFAULTS in main(), or from the saved
    # calibration's camera for commands that use one (validate, try).
    p.add_argument("--camera", type=int, default=None, help="camera index (default 0, or the calibrated camera)")
    p.add_argument("--width", type=int, default=None, help="default 1280, or the calibrated size")
    p.add_argument("--height", type=int, default=None, help="default 720, or the calibrated size")
    p.add_argument("--fps", type=int, default=None, help="default 30")
    p.add_argument("--backend", default=None, choices=["msmf", "dshow", "v4l2", "any"], help=f"default {default_backend()}, or the calibrated one")
    p.add_argument("--fourcc", default=None, help="pixel format to ask for (default MJPG); '' to leave the camera's default")


def _camera_defaults() -> dict:
    from webcamgaze.camera import default_backend

    return {"camera": 0, "width": 1280, "height": 720, "fps": 30, "backend": default_backend(), "fourcc": "MJPG"}


def _fill_camera_args(a) -> None:
    """Record which camera options were given, then fill the rest with defaults."""
    given = set()
    for k, v in _camera_defaults().items():
        if hasattr(a, k):
            if getattr(a, k) is None:
                setattr(a, k, v)
            else:
                given.add(k)
    a._camera_given = given


def _use_saved_camera(a, saved: dict | None) -> None:
    """For options not given on the command line, use the calibration's camera."""
    if not saved:
        return
    given = getattr(a, "_camera_given", set())
    for opt, key in (("camera", "index"), ("width", "width"), ("height", "height"), ("backend", "backend"), ("fourcc", "fourcc")):
        if opt not in given and saved.get(key) is not None:
            setattr(a, opt, saved[key])


def _second_camera_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--camera2", type=int, default=None, help="second camera's index: track with both cameras and average their gaze")
    p.add_argument("--size2", help="second camera's WIDTHxHEIGHT (default: the same as --width and --height)")
    p.add_argument("--backend2", choices=["msmf", "dshow", "v4l2", "any"],
                   help="second camera's capture backend (default: the same as --backend)")  # fmt: skip


def _cfg(a):
    from webcamgaze.camera import CameraConfig

    return CameraConfig(a.camera, a.width, a.height, a.fps, a.backend, a.fourcc)


def _cfg2(a, saved: dict | None = None):
    """The second camera's config: from --camera2 (and --size2), else from a two-camera calibration."""
    from webcamgaze.camera import CameraConfig

    index = getattr(a, "camera2", None)
    if index is None and saved is not None:
        index = saved.get("index")
    if index is None:
        return None
    if getattr(a, "size2", None):
        w, h = _size(a.size2)
    elif getattr(a, "camera2", None) is None and saved is not None:
        w, h = saved.get("width") or a.width, saved.get("height") or a.height
    else:
        w, h = a.width, a.height
    if index == a.camera:
        raise RuntimeError("--camera2 must be a different camera from --camera")
    backend = getattr(a, "backend2", None)
    if backend is None and getattr(a, "camera2", None) is None and saved is not None:
        backend = saved.get("backend")
    return CameraConfig(index, w, h, a.fps, backend or a.backend, a.fourcc)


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


def _snapshot(cfg, folder: Path, warmup: int = 15) -> Path | str:
    """One picture from a camera, after a few frames so exposure has settled."""
    import cv2

    from webcamgaze.camera import Camera

    cam = Camera(cfg, mode="latest")
    try:
        cam.start()
        frame, seq = None, -1
        for _ in range(warmup):
            f = cam.latest_after(seq, timeout=3.0)
            if f is None:
                break
            frame, seq = f, f.seq
    except Exception as e:  # noqa: BLE001 - report and carry on with the next camera
        return f"no picture ({e})"
    finally:
        cam.stop()
    if frame is None:
        return "no picture (no frame came)"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"camera-{cfg.index}.jpg"
    cv2.putText(frame.image, f"index {cfg.index}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
    cv2.imwrite(str(path), frame.image)
    return path


def cmd_capture_test(a) -> int:
    from webcamgaze.camera import CameraConfig
    from webcamgaze.captest import capture_test
    from webcamgaze.targets import OpenCvDisplay

    cfgs = [CameraConfig(a.camera, a.width, a.height, a.fps, a.backend, a.fourcc)]
    if a.camera2 is not None:
        cfgs.append(_cfg2(a))
    geom = _geom(a) if not a.no_window else None
    print(f"About {len(cfgs) + 3} steps of {a.seconds:g} s each. Sit in front of the cameras; a moving dot shows in the last step.")
    r = capture_test(cfgs, seconds=a.seconds, display_factory=None if a.no_window else (lambda: OpenCvDisplay(geom)),
                     on_step=lambda name: print(f"  {name} ...", flush=True))  # fmt: skip
    print("\n================ Capture test (send this back) ================")
    for st in r["steps"]:
        if "error" in st:
            print(f"{st['step']}: error {st['error']}")
            continue
        extra = f" | tracker p50 {st['tracker_ms_p50']} ms" if "tracker_ms_p50" in st else ""
        print(f"{st['step']}: fps {st['fps']} | CPU {st['cpu']['pct_of_machine']}% of machine{extra} | {', '.join(st['formats'])}")
    print(f"Verdict: {r['verdict']}")
    print(f"Saved {_save(r, 'capture-test', a.out)}")
    return 0


def cmd_cameras(a) -> int:
    from webcamgaze import sysinfo
    from webcamgaze.camera import CameraConfig, probe_mode

    names = sysinfo.camera_names()
    if names:
        print("Windows lists these cameras (order may differ from the index):")
        for n in names:
            print(f"  - {n}")
    modes = [tuple(int(v) for v in m.split("x")) for m in a.modes.split(",")]
    shots = None
    if a.snapshot:
        from webcamgaze.paths import results_dir

        shots = results_dir() / f"camera-pictures-{datetime.now():%Y%m%d-%H%M%S}"
    found = []
    for idx in range(a.max_index + 1):
        first = probe_mode(CameraConfig(idx, *modes[0], a.fps, a.backend, a.fourcc), a.timeout, frames=10)
        if "error" in first:
            continue
        print(f"\nCamera index {idx}:")
        entry = {"index": idx, "modes": []}
        for w, h in modes:
            print(f"  trying {w}x{h} (up to {a.timeout:g} s) ...", flush=True)
            info = probe_mode(CameraConfig(idx, w, h, a.fps, a.backend, a.fourcc), a.timeout)
            entry["modes"].append(info)
            if "error" in info:
                print(f"  {w}x{h}: {info['error']}")
            else:
                print(
                    f"  asked {w}x{h}@{a.fps} {a.fourcc or 'default'}: got {info['width']}x{info['height']} "
                    f"{info['fourcc']}, measured {info['measured_fps']} fps"
                )
        if a.snapshot:
            entry["snapshot"] = str(_snapshot(CameraConfig(idx, *modes[0], a.fps, a.backend, a.fourcc), shots))
            print(f"  picture: {entry['snapshot']}")
        found.append(entry)
    if not found:
        print("No camera opened. Close other apps using the camera, or try --backend msmf.")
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


# ---------------------------------------------------------------- Phase 1


def _size(text: str, kind=int):
    w, h = text.lower().split("x")
    return kind(w), kind(h)


def _screen_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--screen-px", help="screen size in pixels, e.g. 3440x1440 (default: the primary screen)")
    p.add_argument("--screen-cm", help="visible screen size in cm, e.g. 93.7x39.2 (default: 0.2724 mm pixels, the MAG401QR)")
    p.add_argument("--distance-cm", type=float, default=60.0, help="eyes to screen (default 60)")
    p.add_argument("--settle", type=float, default=1.0, help="seconds per dot before sampling (default 1.0)")
    p.add_argument("--sample", type=float, default=1.0, help="seconds per dot of sampling (default 1.0)")


def _geom(a):
    from webcamgaze.screen import build_geometry

    px = _size(a.screen_px) if a.screen_px else None
    cm = _size(a.screen_cm, float) if a.screen_cm else None
    g = build_geometry(px, cm, a.distance_cm)
    if cm is None and (g.width_px, g.height_px) != (3440, 1440):
        print(
            f"Note: the screen is {g.width_px}x{g.height_px}. Its size in cm was assumed from the MAG401QR's pixel size; "
            "pass --screen-cm WIDTHxHEIGHT for another monitor."
        )
    return g


def _timing(a):
    from webcamgaze.run import Timing

    return Timing(settle_s=a.settle, sample_s=a.sample, glide_hz=getattr(a, "glide_hz", 30.0))


def _describe_setup(geom, cam: dict | None = None, cam2: dict | None = None) -> str:
    from webcamgaze.screen import windows_scale_percent

    scale = windows_scale_percent()
    s = (
        f"Screen {geom.width_px}x{geom.height_px} px, {geom.width_cm:.1f}x{geom.height_cm:.1f} cm at {geom.distance_cm:g} cm "
        f"({geom.px_per_deg_centre():.1f} px per degree at the centre)"
    )
    if scale:
        s += f", Windows scaling {scale}%"
    if cam:
        s += f" | camera {cam.get('width')}x{cam.get('height')} {cam.get('fourcc')} via {cam.get('backend')}"
    if cam2:
        s += f" | camera 2 (index {cam2.get('index')}) {cam2.get('width')}x{cam2.get('height')} {cam2.get('fourcc')}"
    return s


def print_validation(v: dict) -> None:
    w3, w4, w5 = v["w3"], v["w4"], v["w5"]
    c, o = w3["centre"], w3["outer"]
    print(f"\nW3 {_verdict(w3['pass'])}  accuracy on 21 held-out dots (median of the filtered gaze)")
    print(f"  centre third  {c['median_deg']} deg (limit 3.0), about {c['median_px_at_centre_scale']} px; unfiltered {c['raw_median_deg']} deg")
    print(f"  outer thirds  {o['median_deg']} deg (limit 4.5); unfiltered {o['raw_median_deg']} deg")
    print(f"  bias h/v      centre {c['bias_h_deg']}/{c['bias_v_deg']} deg, outer {o['bias_h_deg']}/{o['bias_v_deg']} deg (+h right, +v down)")
    ad = v.get("w3_adapted")
    if ad and ad.get("all_median_deg") is not None:
        print(f"  with click correction (each dot taught by the ones before, first {ad['warm_dots']} only teach): centre {ad['centre_median_deg']}, "
              f"outer {ad['outer_median_deg']} deg; offset learned h/v {ad['offset_deg'][0]}/{ad['offset_deg'][1]} deg, scale {ad['gain'][0]}/{ad['gain'][1]}")  # fmt: skip
    print(f"W4 {_verdict(w4['pass'])}  jitter while fixating: median {w4['median_rms_deg']} deg RMS (limit 1.0), worst dot {w4['worst_rms_deg']}")
    if "capture_to_gaze_ms" in w5:
        g = w5["capture_to_gaze_ms"]
        print(f"W5 {_verdict(w5['pass'])}  frame capture to gaze sample p50 {g['p50']} ms, p95 {g['p95']} ms (limit 80), {w5['fps']} fps")
    fl = v.get("flash")
    if fl and fl.get("measured"):
        print(f"  screen change to camera frame: median {fl['screen_to_frame_ms']['p50']} ms (display plus camera delay, not in W5)")
    elif fl:
        print(f"  screen-flash timing: {fl.get('note')}")
    cams = v.get("cameras")
    if cams:
        print(f"Two cameras, weights {cams['weights'][0]:.2f}/{cams['weights'][1]:.2f}. Each camera alone, for comparison:")
        for name, key in (("camera 1", "camera1_alone"), ("camera 2", "camera2_alone")):
            c1 = cams[key]
            print(f"  {name}  centre {c1['centre_deg']} deg, outer {c1['outer_deg']} deg, jitter {c1['jitter_deg']} deg")


def _worst(points: list[dict], n: int = 3) -> str:
    pts = [p for p in points if p.get("median_deg") is not None]
    pts.sort(key=lambda p: -p["median_deg"])
    return ", ".join(f"({p['x']},{p['y']}) {p['median_deg']} deg" for p in pts[:n])


def compact_phase1(s: dict) -> str:
    sy, cal, val = s["system"], s["calibration"], s["validation"]
    w3, w4, w5 = val["w3"], val["w4"], val["w5"]
    g = w5.get("capture_to_gaze_ms", {})
    fl = val.get("flash") or {}
    lines = [
        f"webcamgaze {sy['webcamgaze']} | {sy['os']} | Python {sy['python']} | mediapipe {sy['mediapipe']} | opencv {sy['opencv']}",
        s["setup"],
        f"Calibration: frames used {cal['frames_used']}/{cal['frames_in_windows']}"
        + (f" ({cal['frames_gliding']} gliding)" if "frames_gliding" in cal else "")
        + f" | model {cal['model']} alpha {cal['alpha']:g} | "
        f"cross-validated median {cal['cv_median_deg']} deg, fit {cal['fit_median_deg']} deg | eye width {cal.get('eye_width_px')} px",
        f"W3 {_verdict(w3['pass'])}: centre {w3['centre']['median_deg']} deg (raw {w3['centre']['raw_median_deg']}, p80 {w3['centre']['p80_deg']}, "
        f"bias h/v {w3['centre']['bias_h_deg']}/{w3['centre']['bias_v_deg']}) | outer {w3['outer']['median_deg']} deg "
        f"(raw {w3['outer']['raw_median_deg']}, p80 {w3['outer']['p80_deg']}, bias h/v {w3['outer']['bias_h_deg']}/{w3['outer']['bias_v_deg']}) | "
        f"frames {w3['frames_used']}/{w3['frames_in_windows']}",
        f"W4 {_verdict(w4['pass'])}: jitter median {w4['median_rms_deg']} deg, worst {w4['worst_rms_deg']}",
        f"W5 {_verdict(w5.get('pass', False))}: capture to gaze p50/p95 {g.get('p50')}/{g.get('p95')} ms | tracker p50/p95 "
        f"{w5.get('tracker_ms', {}).get('p50')}/{w5.get('tracker_ms', {}).get('p95')} ms | {w5.get('fps')} fps | "
        f"screen to frame p50 {fl.get('screen_to_frame_ms', {}).get('p50')} ms | dot reached p50 {w5.get('dot_arrival_ms', {}).get('p50')} ms",
    ]
    c2 = cal.get("camera2")
    if c2:
        cams = val.get("cameras", {})
        a1, a2 = cams.get("camera1_alone", {}), cams.get("camera2_alone", {})
        tr2 = cams.get("camera2_tracker_ms") or {}
        lines.insert(3, f"Camera 2: model {c2['model']} alpha {c2['alpha']:g} | cross-validated {c2['cv_median_deg']} deg | eye width "
                        f"{c2.get('eye_width_px')} px | {cams.get('camera2_fps')} fps, tracker p50 {tr2.get('p50')} ms | weights {cal['weights']}")  # fmt: skip
        lines.append(f"Alone: camera 1 centre/outer/jitter {a1.get('centre_deg')}/{a1.get('outer_deg')}/{a1.get('jitter_deg')} | "
                     f"camera 2 {a2.get('centre_deg')}/{a2.get('outer_deg')}/{a2.get('jitter_deg')} deg")  # fmt: skip
    w6 = s.get("w6")
    if w6 and "growth_deg" in w6:
        lines.append(f"W6 {_verdict(w6['pass'])}: {w6['before_deg']} -> {w6['after_deg']} deg after {w6['minutes']} min ({w6['growth_deg']:+}) | "
                     f"centre {w6['centre_after_deg']} outer {w6['outer_after_deg']}")  # fmt: skip
        ad = w6.get("adapted")
        if ad:
            lines.append(f"W6 with click correction {_verdict(ad['pass'])}: {ad['before_deg']} -> {ad['after_deg']} deg ({ad['growth_deg']:+}) | "
                         f"centre {ad['centre_after_deg']} outer {ad['outer_after_deg']}")  # fmt: skip
    elif w6:
        lines.append(f"W6 not run: {w6.get('note')}")
    ad = val.get("w3_adapted")
    if ad and ad.get("all_median_deg") is not None:
        lines.append(f"W3 with click correction: centre {ad['centre_median_deg']} outer {ad['outer_median_deg']} deg | offset h/v {ad['offset_deg'][0]}/{ad['offset_deg'][1]} scale {ad['gain'][0]}/{ad['gain'][1]}")
    lines.append(f"Worst dots: {_worst(val['points'])}")
    return "\n".join(lines)


def _beep() -> None:
    try:
        import winsound

        winsound.MessageBeep()
    except ImportError:
        print("\a", end="", flush=True)


def _wait_minutes(minutes: float) -> float:
    """Countdown in the console; Ctrl+C ends the wait early. Returns minutes waited."""
    start = time.monotonic()
    end = start + minutes * 60
    print(f"\nNow use the PC normally for {minutes:g} minutes from your usual seat: read, browse, work.")
    print("Don't recalibrate or move the camera or the screen. Press Ctrl+C to end the wait early.")
    try:
        while time.monotonic() < end:
            left = end - time.monotonic()
            print(f"  {int(left // 60):2d}:{int(left % 60):02d} left", flush=True)
            time.sleep(min(60.0, max(0.1, left)))
    except KeyboardInterrupt:
        print("  wait ended early")
    _beep()
    return (time.monotonic() - start) / 60


def _calibrate(a, geom, params):
    from webcamgaze.phase1 import calibrate_and_validate, open_session

    with open_session(_cfg(a), geom, None, None, cfg2=_cfg2(a)) as s:
        print(_describe_setup(geom, s.camera_info, s.camera2_info))
        style = _dots(a)
        res = calibrate_and_validate(s, geom, _timing(a), params, flash=not a.no_flash, head_moves=not a.no_head_moves,
                                     click=style == "click", glide=style == "glide")  # fmt: skip
        res["setup"] = _describe_setup(geom, s.camera_info, s.camera2_info)
    return res


def _dots(a) -> str:
    """Calibration style: glide (default), click, or timed (--timed-dots, kept from 0.2.x)."""
    return "timed" if getattr(a, "timed_dots", False) else getattr(a, "dots", "glide")


def _active_estimator(a):
    """The saved calibration's estimator and the second camera's config, if it used two."""
    from webcamgaze.phase1 import load_active, load_second
    from webcamgaze.run import DualEstimator, GazeEstimator

    model, geom, cam_saved, params = load_active()
    if getattr(a, "fixation", None) is not None:
        from dataclasses import replace

        params = replace(params, fixation_deg=a.fixation)
    _use_saved_camera(a, cam_saved)
    second = load_second()
    if second is None:
        if getattr(a, "camera2", None) is not None:
            raise RuntimeError("The saved calibration used one camera. Calibrate with --camera2 to use two.")
        return GazeEstimator(model, geom, params), None, model, geom, cam_saved, params, None
    model2, cam2_saved, weights = second
    est = DualEstimator((model, model2), weights, geom, params)
    return est, _cfg2(a, cam2_saved), model, geom, cam_saved, params, second


def cmd_calibrate(a) -> int:
    from webcamgaze import sysinfo
    from webcamgaze.filters import OneEuroParams

    geom = _geom(a)
    res = _calibrate(a, geom, OneEuroParams())
    res["system"] = sysinfo.collect()
    print_validation(res["validation"])
    path = _save(res, "calibrate", a.out)
    print(f"\nSaved {path}")
    v = res["validation"]
    return 0 if v["w3"]["pass"] and v["w4"]["pass"] and v["w5"].get("pass") else 2


def _validate_with_active(a, flash: bool) -> dict:
    from webcamgaze.evaluate import evaluate_dual, evaluate_run
    from webcamgaze.phase1 import check_match, check_second, open_session, validate

    est, cfg2, model, geom, cam_saved, params, second = _active_estimator(a)
    with open_session(_cfg(a), geom, est, None, cfg2=cfg2) as s:
        why = check_match(geom, cam_saved, _geom(a), s.camera_info) + check_second(second, s.camera2_info)
        if why:
            raise RuntimeError("The saved calibration does not fit this setup: " + "; ".join(why) + ". Run `wcg calibrate`.")
        run = validate(s, geom, _timing(a), flash)
    if second is not None:
        r = evaluate_dual(run, (model, second[0]), second[2], geom, params)
    else:
        r = evaluate_run(run, model, geom, params)
    r["run"] = str(run.folder)
    return r


def cmd_validate(a) -> int:
    r = _validate_with_active(a, not a.no_flash)
    print_validation(r)
    print(f"Saved {_save(r, 'validate', a.out)}")
    return 0 if r["w3"]["pass"] else 2


def cmd_phase1(a) -> int:
    from webcamgaze import sysinfo
    from webcamgaze.evaluate import drift
    from webcamgaze.filters import OneEuroParams

    started = time.time()
    system = sysinfo.collect()
    geom = _geom(a)
    res = _calibrate(a, geom, OneEuroParams())
    res["system"] = system
    print_validation(res["validation"])
    if a.drift_minutes > 0:
        waited = _wait_minutes(a.drift_minutes)
        print("\nSecond accuracy check (W6). The window opens again; press Space when ready.")
        second = _validate_with_active(a, flash=False)
        print_validation(second)
        res["validation_later"] = second
        res["w6"] = drift(res["validation"], second, waited)
    else:
        res["w6"] = {"pass": False, "note": "skipped (--drift-minutes 0)"}
    res["minutes_total"] = round((time.time() - started) / 60, 1)
    path = _save(res, "phase1", a.summary)
    print("\n================ Phase 1 summary (send this back) ================")
    print(compact_phase1(res))
    print("==================================================================")
    print(f"Full results: {path}")
    v = res["validation"]
    w6_ok = res["w6"].get("pass") or (res["w6"].get("adapted") or {}).get("pass")
    ok = v["w3"]["pass"] and v["w4"]["pass"] and v["w5"].get("pass") and w6_ok
    return 0 if ok else 2


def cmd_try(a) -> int:
    from webcamgaze.phase1 import check_match, check_second, live_view, open_session

    est, cfg2, model, geom, cam_saved, params, second = _active_estimator(a)
    with open_session(_cfg(a), geom, est, None, cfg2=cfg2) as s:
        why = check_match(geom, cam_saved, geom, s.camera_info) + check_second(second, s.camera2_info)
        if why:
            print("Warning: " + "; ".join(why) + ". Gaze will be off until you calibrate again.")
        out = live_view(s, a.seconds, adapt=not a.no_adapt)
    corr = out.get("click_correction")
    if corr:
        print(f"Click correction: {corr['accepted']} clicks used, {corr['ignored']} ignored; shift h/v {corr['shift_deg'][0]}/{corr['shift_deg'][1]} deg, scale {corr['gain'][0]}/{corr['gain'][1]} (kept for next time)")
    return 0


def cmd_refit(a) -> int:
    from webcamgaze.filters import OneEuroParams
    from webcamgaze.phase1 import refit

    params = OneEuroParams(a.min_cutoff, a.beta)
    t0 = time.perf_counter()
    r = refit(Path(a.calibration), [Path(v) for v in a.validation], None, params)
    print(f"Fitted and scored in {time.perf_counter() - t0:.1f} s")
    c = r["calibration"]
    parts = [c.get("seconds", {})] + ([c["camera2"].get("seconds", {})] if c.get("camera2") else [])
    print(f"  BLAS threads {os.environ.get('OPENBLAS_NUM_THREADS')} of {os.cpu_count()} processors; loading {c.get('load_s')} s; " + "; ".join(f"camera {k + 1}: features {p.get('features')} s, fit {p.get('fit')} s"
                                                       for k, p in enumerate(parts)))  # fmt: skip
    print(f"Calibration: model {c['model']} alpha {c['alpha']:g}, cross-validated {c['cv_median_deg']} deg, frames {c['frames_used']}")
    if c.get("camera2"):
        c2 = c["camera2"]
        print(f"Camera 2: model {c2['model']} alpha {c2['alpha']:g}, cross-validated {c2['cv_median_deg']} deg, frames {c2['frames_used']}; "
              f"weights {c['weights']}")  # fmt: skip
    for v in r["validations"]:
        print(f"\n{v['run']}")
        print_validation(v)
    if "w6" in r:
        print(f"\nW6 {_verdict(r['w6']['pass'])}: {r['w6'].get('before_deg')} -> {r['w6'].get('after_deg')} deg")
        ad = r["w6"].get("adapted")
        if ad:
            print(f"W6 with click correction {_verdict(ad['pass'])}: {ad['before_deg']} -> {ad['after_deg']} deg ({ad['growth_deg']:+})")
    print(f"Saved {_save(r, 'refit', a.out)}")
    return 0


def cmd_drift_report(a) -> int:
    from webcamgaze.evaluate import drift_report
    from webcamgaze.filters import OneEuroParams
    from webcamgaze.run import RunData
    from webcamgaze.screen import ScreenGeometry

    cal = RunData.load(Path(a.calibration))
    vals = [RunData.load(Path(v)) for v in a.validation]
    geom = ScreenGeometry.from_dict(cal.meta["screen"])
    print("Fitting every model on each camera; this can take a few minutes ...", flush=True)
    r = drift_report(cal, vals, geom, OneEuroParams(a.min_cutoff, a.beta))
    print("\n================ Drift report (send this back) ================")
    print(f"calibration {Path(a.calibration).name} | checks {', '.join(Path(v).name for v in a.validation)}")
    for cam in r["cameras"]:
        print(f"{cam['camera']}:")
        cond = cam["conditions"]
        for label, c in [("calibration", cond["calibration"])] + [(f"check {k + 1}", c) for k, c in enumerate(cond["checks"])]:
            print(f"  {label:11s} " + " ".join(f"{k} {c.get(k)}" for k in ("yaw", "pitch", "roll", "tx", "ty", "tz", "ear", "brightness", "eye_width_px")))
        for m in cam["models"]:
            checks = " | ".join(f"check {k + 1} all {c['all_deg']} centre {c['centre_deg']} outer {c['outer_deg']} bias {c['bias_h_deg']}/{c['bias_v_deg']} recentred {c['after_offset_deg']}"
                                for k, c in enumerate(m["checks"]))  # fmt: skip
            print(f"  {m['model']:10s} alpha {m['alpha']:g} cv {m['cv_deg']} | {checks}")
    print(f"Saved {_save(r, 'drift-report', a.out)}")
    return 0


# ---------------------------------------------------------------- Beam Eye Tracker


def print_beam(v: dict, name: str = "Beam") -> None:
    print_validation(v)
    w5, oe, cf = v["w5"], v["with_one_euro"], v["confidence"]
    arr = w5.get("dot_arrival_ms", {})
    if name != "Beam":
        co = v.get("coords") or {}
        ad = v.get("w3_adapted") or {}
        print(f"W5 not measured ({name} gives no frame times). {name} sends {w5.get('beam_hz')} samples/s; "
              f"a new dot is reached in {arr.get('p50')} ms median, your own eye reaction included")  # fmt: skip
        print(f"  with our smoothing on top: centre {oe['centre_median_deg']} deg, outer {oe['outer_median_deg']} deg, jitter {oe['jitter_deg']} deg")
        if ad.get("all_median_deg") is not None:
            print(f"  with our click correction on top: centre {ad['centre_median_deg']} deg, outer {ad['outer_median_deg']} deg")
        print(f"  pixels: {co.get('used')} (x{co.get('scale')}), {co.get('how')}; the other scale scores {co.get('other')}")
        return
    print(f"W5 not measured (Beam keeps its own clock). Beam sends {w5.get('beam_hz')} samples/s; "
          f"a new dot is reached in {arr.get('p50')} ms median, your own eye reaction included")  # fmt: skip
    print(f"  with our smoothing on top: centre {oe['centre_median_deg']} deg, outer {oe['outer_median_deg']} deg, jitter {oe['jitter_deg']} deg")
    print(f"  Beam confidence per sample: high {cf['high']}, medium {cf['medium']}, low {cf['low']}, lost {cf['lost']} (used: {v['min_confidence']} and up)")


def compact_beam(s: dict) -> str:
    sy, val = s["system"], s["validation"]
    w3, w4, w5, oe, cf = val["w3"], val["w4"], val["w5"], val["with_one_euro"], val["confidence"]
    arr = w5.get("dot_arrival_ms", {})
    lines = [
        f"webcamgaze {sy['webcamgaze']} | {sy['os']} | Python {sy['python']} | Beam SDK {s.get('beam_sdk')}",
        s["setup"],
        f"W3 {_verdict(w3['pass'])}: centre {w3['centre']['median_deg']} deg (p80 {w3['centre']['p80_deg']}, bias h/v "
        f"{w3['centre']['bias_h_deg']}/{w3['centre']['bias_v_deg']}) | outer {w3['outer']['median_deg']} deg (p80 {w3['outer']['p80_deg']}, "
        f"bias h/v {w3['outer']['bias_h_deg']}/{w3['outer']['bias_v_deg']}) | samples {w3['frames_used']}/{w3['frames_in_windows']}",
        f"W4 {_verdict(w4['pass'])}: jitter median {w4['median_rms_deg']} deg, worst {w4['worst_rms_deg']} | with our smoothing: "
        f"centre {oe['centre_median_deg']} outer {oe['outer_median_deg']} jitter {oe['jitter_deg']}",
        f"W5 not measured: Beam {w5.get('beam_hz')} samples/s, interval p95 {(w5.get('beam_interval_ms') or {}).get('p95')} ms, "
        f"delivery spread p95 {w5.get('delivery_spread_ms', {}).get('p95')} ms | dot reached p50/p95 {arr.get('p50')}/{arr.get('p95')} ms",
        f"Confidence: high {cf['high']} medium {cf['medium']} low {cf['low']} lost {cf['lost']} (min {val['min_confidence']})",
    ]
    w6 = s.get("w6")
    if w6 and "growth_deg" in w6:
        lines.append(f"W6 {_verdict(w6['pass'])}: {w6['before_deg']} -> {w6['after_deg']} deg after {w6['minutes']} min ({w6['growth_deg']:+}) | "
                     f"centre {w6['centre_after_deg']} outer {w6['outer_after_deg']}")  # fmt: skip
        ad = w6.get("adapted")
        if ad:
            lines.append(f"W6 with click correction {_verdict(ad['pass'])}: {ad['before_deg']} -> {ad['after_deg']} deg ({ad['growth_deg']:+}) | "
                         f"centre {ad['centre_after_deg']} outer {ad['outer_after_deg']}")  # fmt: skip
    elif w6:
        lines.append(f"W6 not run: {w6.get('note')}")
    ad = val.get("w3_adapted")
    if ad and ad.get("all_median_deg") is not None:
        lines.append(f"W3 with click correction: centre {ad['centre_median_deg']} outer {ad['outer_median_deg']} deg | offset h/v {ad['offset_deg'][0]}/{ad['offset_deg'][1]} scale {ad['gain'][0]}/{ad['gain'][1]}")
    lines.append(f"Worst dots: {_worst(val['points'])}")
    return "\n".join(lines)


def compact_gazepointer(s: dict) -> str:
    sy, val = s["system"], s["validation"]
    w3, w4, w5, oe, co = val["w3"], val["w4"], val["w5"], val["with_one_euro"], val.get("coords") or {}
    arr = w5.get("dot_arrival_ms", {})
    lines = [
        f"webcamgaze {sy['webcamgaze']} | {sy['os']} | Python {sy['python']} | GazePointer",
        s["setup"],
        f"W3 {_verdict(w3['pass'])}: centre {w3['centre']['median_deg']} deg (p80 {w3['centre']['p80_deg']}, bias h/v "
        f"{w3['centre']['bias_h_deg']}/{w3['centre']['bias_v_deg']}) | outer {w3['outer']['median_deg']} deg (p80 {w3['outer']['p80_deg']}, "
        f"bias h/v {w3['outer']['bias_h_deg']}/{w3['outer']['bias_v_deg']}) | samples {w3['frames_used']}/{w3['frames_in_windows']}",
        f"W4 {_verdict(w4['pass'])}: jitter median {w4['median_rms_deg']} deg, worst {w4['worst_rms_deg']} | with our smoothing: "
        f"centre {oe['centre_median_deg']} outer {oe['outer_median_deg']} jitter {oe['jitter_deg']}",
        f"W5 not measured: {w5.get('beam_hz')} samples/s, interval p95 {(w5.get('beam_interval_ms') or {}).get('p95')} ms | "
        f"dot reached p50/p95 {arr.get('p50')}/{arr.get('p95')} ms",
        f"Pixels: {co.get('used')} x{co.get('scale')} ({co.get('how')}); other scale all-median {co.get('other')}",
    ]
    ad = val.get("w3_adapted")
    if ad and ad.get("all_median_deg") is not None:
        lines.append(f"W3 with click correction: centre {ad['centre_median_deg']} outer {ad['outer_median_deg']} deg | offset h/v {ad['offset_deg'][0]}/{ad['offset_deg'][1]} scale {ad['gain'][0]}/{ad['gain'][1]}")
    w6 = s.get("w6")
    if w6 and "growth_deg" in w6:
        lines.append(f"W6 {_verdict(w6['pass'])}: {w6['before_deg']} -> {w6['after_deg']} deg after {w6['minutes']} min ({w6['growth_deg']:+}) | "
                     f"centre {w6['centre_after_deg']} outer {w6['outer_after_deg']}")  # fmt: skip
    elif w6:
        lines.append(f"W6 not run: {w6.get('note')}")
    lines.append(f"Worst dots: {_worst(val['points'])}")
    return "\n".join(lines)


def cmd_gazepointer(a) -> int:
    from webcamgaze import sysinfo
    from webcamgaze.evaluate import drift
    from webcamgaze.gazepointer import GazeFlowClient
    from webcamgaze.phase1 import gazepointer_check, gazepointer_live, gazepointer_validate
    from webcamgaze.targets import OpenCvDisplay

    geom = _geom(a)

    def client():
        c = GazeFlowClient(port=a.port, app_key=a.app_key)
        c.connect()
        return c

    if a.check:
        c = client()
        try:
            r = gazepointer_check(c, geom, a.seconds or 5.0)
        finally:
            c.close()
        print(json.dumps(r, indent=2))
        if not r["samples"]:
            print("No samples from GazePointer. Is it running and calibrated, with tracking on?")
        return 0 if r["samples"] else 2

    started = time.time()
    c = client()
    try:
        display = OpenCvDisplay(geom)
        display.open()
        try:
            if a.live:
                print(json.dumps(gazepointer_live(display, c, geom, a.seconds, a.coords)))
                return 0
            print(_describe_setup(geom) + " | gaze from GazePointer")
            run, first = gazepointer_validate(display, c, geom, _timing(a), a.coords)
        finally:
            display.close()
        first["run"] = str(run.folder)
        print_beam(first, "GazePointer")
        res = {"source": "gazepointer", "setup": _describe_setup(geom) + " | GazePointer", "validation": first, "system": sysinfo.collect()}
        if a.drift_minutes > 0:
            waited = _wait_minutes(a.drift_minutes)
            print("\nSecond accuracy check (W6). The window opens again; press Space when ready.")
            display = OpenCvDisplay(geom)
            display.open()
            try:
                run2, second = gazepointer_validate(display, c, geom, _timing(a), a.coords)
            finally:
                display.close()
            second["run"] = str(run2.folder)
            print_beam(second, "GazePointer")
            res["validation_later"] = second
            res["w6"] = drift(first, second, waited)
        else:
            res["w6"] = {"pass": False, "note": "skipped (--drift-minutes 0)"}
    finally:
        c.close()
    res["minutes_total"] = round((time.time() - started) / 60, 1)
    path = _save(res, "gazepointer", a.summary)
    print("\n================ GazePointer summary (send this back) ================")
    print(compact_gazepointer(res))
    print("======================================================================")
    print(f"Full results: {path}")
    ok = first["w3"]["pass"] and first["w4"]["pass"] and res["w6"].get("pass")
    return 0 if ok else 2


def cmd_gazepointer_score(a) -> int:
    from webcamgaze.evaluate import drift, evaluate_gazepointer_run
    from webcamgaze.run import RunData
    from webcamgaze.screen import ScreenGeometry

    out = {"validations": []}
    results = []
    for folder in a.runs:
        run = RunData.load(Path(folder))
        geom = ScreenGeometry.from_dict(run.meta["screen"])
        r = evaluate_gazepointer_run(run, geom, a.coords)
        r["run"] = folder
        results.append(r)
        out["validations"].append(r)
        print(f"\n{folder}")
        print_beam(r, "GazePointer")
    if len(results) >= 2:
        out["w6"] = drift(results[0], results[-1], minutes=float("nan"))
        print(f"\nW6 {_verdict(out['w6']['pass'])}: {out['w6']['before_deg']} -> {out['w6']['after_deg']} deg")
    print(f"Saved {_save(out, 'gazepointer-score', a.out)}")
    return 0


def _min_conf(a) -> int:
    from webcamgaze.beam import CONFIDENCE

    return CONFIDENCE[a.min_confidence]


def cmd_beam(a) -> int:
    from webcamgaze import sysinfo
    from webcamgaze.beam import connect, load_sdk, sdk_version
    from webcamgaze.evaluate import drift
    from webcamgaze.phase1 import beam_check, beam_live, beam_validate
    from webcamgaze.targets import OpenCvDisplay

    sdk = load_sdk()
    geom = _geom(a)
    if a.check:
        api = connect(sdk, (0, 0, geom.width_px, geom.height_px))
        r = beam_check(api, sdk, geom, a.seconds or 5.0)
        print(json.dumps(r, indent=2))
        if not r["samples"]:
            print("No samples from Beam. Open the Beam Eye Tracker app, sign in, turn tracking on, and try again.")
        return 0 if r["samples"] else 2

    started = time.time()
    display = OpenCvDisplay(geom)
    display.open()
    try:
        rect = tuple(display.rect) if display.rect else (0, 0, geom.width_px, geom.height_px)
        api = connect(sdk, rect)
        if a.live:
            print(json.dumps(beam_live(display, api, sdk, geom, a.seconds)))
            return 0
        print(_describe_setup(geom) + " | gaze from Beam Eye Tracker (Eyeware)")
        run, first = beam_validate(display, api, sdk, geom, _timing(a), _min_conf(a))
    finally:
        display.close()
    first["run"] = str(run.folder)
    print_beam(first)
    res = {"source": "beam", "beam_sdk": sdk_version(api), "setup": _describe_setup(geom) + " | Beam Eye Tracker", "validation": first,
           "system": sysinfo.collect()}  # fmt: skip
    if a.drift_minutes > 0:
        waited = _wait_minutes(a.drift_minutes)
        print("\nSecond accuracy check (W6). The window opens again; press Space when ready.")
        display = OpenCvDisplay(geom)
        display.open()
        try:
            run2, second = beam_validate(display, api, sdk, geom, _timing(a), _min_conf(a))
        finally:
            display.close()
        second["run"] = str(run2.folder)
        print_beam(second)
        res["validation_later"] = second
        res["w6"] = drift(first, second, waited)
    else:
        res["w6"] = {"pass": False, "note": "skipped (--drift-minutes 0)"}
    res["minutes_total"] = round((time.time() - started) / 60, 1)
    path = _save(res, "beam", a.summary)
    print("\n================ Beam summary (send this back) ================")
    print(compact_beam(res))
    print("===============================================================")
    print(f"Full results: {path}")
    ok = first["w3"]["pass"] and first["w4"]["pass"] and res["w6"].get("pass")
    return 0 if ok else 2


def cmd_beam_score(a) -> int:
    from webcamgaze.evaluate import drift, evaluate_beam_run
    from webcamgaze.run import RunData
    from webcamgaze.screen import ScreenGeometry

    out = {"validations": []}
    results = []
    for folder in a.runs:
        run = RunData.load(Path(folder))
        geom = ScreenGeometry.from_dict(run.meta["screen"])
        r = evaluate_beam_run(run, geom, _min_conf(a))
        r["run"] = folder
        results.append(r)
        out["validations"].append(r)
        print(f"\n{folder}")
        print_beam(r)
    if len(results) >= 2:
        out["w6"] = drift(results[0], results[-1], minutes=float("nan"))
        print(f"\nW6 {_verdict(out['w6']['pass'])}: {out['w6']['before_deg']} -> {out['w6']['after_deg']} deg")
    print(f"Saved {_save(out, 'beam-score', a.out)}")
    return 0


def cmd_ir_probe(a) -> int:
    from webcamgaze import irprobe
    from webcamgaze.paths import data_home

    if a.list:
        print(json.dumps(irprobe.list_sources_dicts(), indent=2))
        return 0
    folder = Path(a.out) if a.out else data_home() / "ir-probe" / datetime.now().strftime("%Y%m%d-%H%M%S")
    print(f"Recording {a.seconds:g} s from the IR camera. Sit as you do for calibration and look at the screen centre.")
    summary, folder = irprobe.run_probe(a.source, a.seconds, a.format, a.keep, folder)
    print(irprobe.summary_text(summary, folder))
    return 0 if summary["frames"] else 2


class _Parser(argparse.ArgumentParser):
    """Fills camera options that were not given, remembering which were (see _use_saved_camera)."""

    def parse_args(self, args=None, namespace=None):  # type: ignore[override]
        a = super().parse_args(args, namespace)
        _fill_camera_args(a)
        return a


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="wcg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True, parser_class=argparse.ArgumentParser)

    sub.add_parser("info", help="machine facts and camera names").set_defaults(func=cmd_info)

    c = sub.add_parser("cameras", help="probe camera indices and modes")
    _camera_args(c)
    c.add_argument("--max-index", type=int, default=3)
    c.add_argument("--modes", default="640x480,1280x720,1920x1080")
    c.add_argument("--timeout", type=float, default=25.0, help="seconds to wait for each mode before reporting it as stalled")
    c.add_argument("--snapshot", action="store_true", help="save one picture from each camera, labelled with its index, to tell them apart")
    c.add_argument("--out")
    c.set_defaults(func=cmd_cameras)

    ct = sub.add_parser("capture-test", help="frame rate of one or two cameras alone, together, with tracking and with the window")
    _camera_args(ct)
    _second_camera_args(ct)
    ct.add_argument("--seconds", type=float, default=8.0, help="seconds measured per step (default 8)")
    ct.add_argument("--no-window", action="store_true", help="skip the step with the full-screen window")
    ct.add_argument("--distance-cm", type=float, default=60.0)
    ct.add_argument("--screen-px")
    ct.add_argument("--screen-cm")
    ct.add_argument("--out")
    ct.set_defaults(func=cmd_capture_test)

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

    c1 = sub.add_parser("calibrate", help="calibrate, then check accuracy (W3, W4, W5)")
    _camera_args(c1)
    _second_camera_args(c1)
    _screen_args(c1)
    c1.add_argument("--dots", choices=("glide", "click", "timed"), default="glide",
                    help="calibration style: glide (default; a gliding dot on changing screen brightness), click (28 dots, "
                         "each waits for a click or Space, as in 0.2.16), timed (28 dots that move on by themselves)")
    c1.add_argument("--no-head-moves", action="store_true", help="skip the 4 head-move rounds")
    c1.add_argument("--glide-hz", type=float, default=30.0, help="redraws a second of the gliding dot (lower if the camera loses frames)")
    c1.add_argument("--timed-dots", action="store_true", help=argparse.SUPPRESS)
    c1.add_argument("--no-flash", action="store_true", help="skip the 6-second screen-flash delay check")
    c1.add_argument("--out")
    c1.set_defaults(func=cmd_calibrate)

    v1 = sub.add_parser("validate", help="accuracy check with the saved calibration")
    _camera_args(v1)
    _second_camera_args(v1)
    _screen_args(v1)
    v1.add_argument("--no-flash", action="store_true")
    v1.add_argument("--out")
    v1.set_defaults(func=cmd_validate)

    p1 = sub.add_parser("phase1", help="calibrate, check, wait, check again (W3 to W6)")
    _camera_args(p1)
    _second_camera_args(p1)
    _screen_args(p1)
    p1.add_argument("--dots", choices=("glide", "click", "timed"), default="glide",
                    help="calibration style: glide (default; a gliding dot on changing screen brightness), click (28 dots, "
                         "each waits for a click or Space, as in 0.2.16), timed (28 dots that move on by themselves)")
    p1.add_argument("--no-head-moves", action="store_true", help="skip the 4 head-move rounds")
    p1.add_argument("--glide-hz", type=float, default=30.0, help="redraws a second of the gliding dot (lower if the camera loses frames)")
    p1.add_argument("--timed-dots", action="store_true", help=argparse.SUPPRESS)
    p1.add_argument("--no-flash", action="store_true")
    p1.add_argument("--drift-minutes", type=float, default=15.0, help="wait before the second check (default 15, 0 skips W6)")
    p1.add_argument("--summary", help="where to write the summary JSON")
    p1.set_defaults(func=cmd_phase1)

    t1 = sub.add_parser("try", help="show the live gaze point full screen")
    _camera_args(t1)
    _second_camera_args(t1)
    t1.add_argument("--seconds", type=float, default=None, help="stop after this long (default: Esc)")
    t1.add_argument("--fixation", type=float, default=None,
                    help="hold the point still while your eyes stay within this many degrees (default 2; 0 turns it off)")
    t1.add_argument("--no-adapt", action="store_true", help="turn off click correction (on by default: each click where you look corrects the gaze)")
    t1.set_defaults(func=cmd_try)

    bm = sub.add_parser("beam", help="score Beam Eye Tracker's gaze on the same dots (W3, W4, W6); Beam installed separately")
    _screen_args(bm)
    bm.add_argument("--check", action="store_true", help="only connect to Beam and listen for a few seconds; no window, nothing recorded")
    bm.add_argument("--live", action="store_true", help="show Beam's gaze point full screen (Esc to stop); nothing recorded")
    bm.add_argument("--seconds", type=float, default=None, help="how long --check or --live runs")
    bm.add_argument("--min-confidence", default="medium", choices=["low", "medium", "high"], help="lowest Beam confidence to score (default medium)")
    bm.add_argument("--drift-minutes", type=float, default=15.0, help="wait before the second check (default 15, 0 skips W6)")
    bm.add_argument("--summary", help="where to write the summary JSON")
    bm.set_defaults(func=cmd_beam)

    bs = sub.add_parser("beam-score", help="score saved Beam runs again, oldest first")
    bs.add_argument("runs", nargs="+", help="beam-validation run folders")
    bs.add_argument("--min-confidence", default="medium", choices=["low", "medium", "high"])
    bs.add_argument("--out")
    bs.set_defaults(func=cmd_beam_score)

    gp = sub.add_parser("gazepointer", help="score GazePointer's gaze on the same dots (W3, W4, W6); GazePointer installed separately")
    _screen_args(gp)
    gp.add_argument("--check", action="store_true", help="only connect to GazePointer and listen for a few seconds; no window, nothing recorded")
    gp.add_argument("--live", action="store_true", help="show GazePointer's gaze point full screen (Esc to stop); nothing recorded")
    gp.add_argument("--seconds", type=float, default=None, help="how long --check or --live runs")
    gp.add_argument("--coords", default="auto", choices=["auto", "physical", "logical"],
                    help="whether GazePointer reports physical pixels or Windows-scaled ones (default auto: worked out from the mouse cursor)")
    gp.add_argument("--port", type=int, default=43333, help="GazePointer's data port on this PC (default 43333)")
    gp.add_argument("--app-key", default="AppKeyDemo", help="GazeFlow AppKey (default: the documented test key)")
    gp.add_argument("--drift-minutes", type=float, default=15.0, help="wait before the second check (default 15, 0 skips W6)")
    gp.add_argument("--summary", help="where to write the summary JSON")
    gp.set_defaults(func=cmd_gazepointer)

    gs = sub.add_parser("gazepointer-score", help="score saved GazePointer runs again, oldest first")
    gs.add_argument("runs", nargs="+", help="gazepointer-validation run folders")
    gs.add_argument("--coords", default="auto", choices=["auto", "physical", "logical"])
    gs.add_argument("--out")
    gs.set_defaults(func=cmd_gazepointer_score)

    ir = sub.add_parser("ir-probe", help="record a few seconds from the IR (Windows Hello) camera and measure the eyes; needs the [ir] extra")
    ir.add_argument("--list", action="store_true", help="list IR cameras and their formats, record nothing")
    ir.add_argument("--source", type=int, default=0, help="IR camera index from --list (default 0)")
    ir.add_argument("--seconds", type=float, default=5.0, help="how long to record (default 5)")
    ir.add_argument("--format", help="WxH to request, e.g. 640x480 (default: the largest offered)")
    ir.add_argument("--keep", type=int, default=10, help="how many raw IR frames to save as PNG besides the eye close-ups (default 10, 0 for none)")
    ir.add_argument("--out", help="folder for the images and summary.json")
    ir.set_defaults(func=cmd_ir_probe)

    r1 = sub.add_parser("refit", help="fit and score again from saved runs")
    r1.add_argument("calibration", help="calibration run folder")
    r1.add_argument("validation", nargs="*", help="validation run folders, oldest first")
    r1.add_argument("--min-cutoff", type=float, default=0.3, help="One Euro min cutoff in Hz")
    r1.add_argument("--beta", type=float, default=0.01, help="One Euro beta per deg/s")
    r1.add_argument("--out")
    r1.set_defaults(func=cmd_refit)

    dr = sub.add_parser("drift-report", help="head pose, light and every model's error in each check, per camera")
    dr.add_argument("calibration", help="calibration run folder")
    dr.add_argument("validation", nargs="+", help="validation run folders, oldest first")
    dr.add_argument("--min-cutoff", type=float, default=0.3)
    dr.add_argument("--beta", type=float, default=0.01)
    dr.add_argument("--out")
    dr.set_defaults(func=cmd_drift_report)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    except Exception as e:
        from webcamgaze.targets import Aborted

        if isinstance(e, Aborted):
            print("\nStopped with Esc. Nothing was scored; run the command again when ready.")
            return 130
        if not isinstance(e, RuntimeError):
            raise
        print(f"Error: {e}", file=sys.stderr)
        return 1
