"""Phase 1 flows: calibrate, validate, drift check, live view, offline refit.

The active calibration lives in calibration.json under the data folder
(%LOCALAPPDATA%\\WebCamGaze on Windows). It records the screen and camera it was
made for; a different screen size or camera resolution means calibrate again.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from webcamgaze.camera import Camera, CameraConfig
from webcamgaze.evaluate import drift, evaluate_dual, evaluate_run, fit_dual, fit_from_run
from webcamgaze.filters import OneEuroParams
from webcamgaze.gazemodel import GazeModel
from webcamgaze.paths import data_home
from webcamgaze.run import DualEstimator, GazeEstimator, LiveSession, RunData, Timing, flash_test, make_run, new_run_folder, show_glide, show_targets, wait_for_start
from webcamgaze.screen import ScreenGeometry, windows_scale_percent
from webcamgaze.targets import ESC, HEAD_MOVES, Aborted, Display, OpenCvDisplay, calibration_targets, glide_plan, head_move_targets, validation_targets

CALIBRATION_FILE = "calibration.json"
CLICK_OFFSET_FILE = "click-offset.json"  # click correction learned on top of calibration.json


def fit_while_showing(display: Display, work: Callable, log: Callable[[str], None] = print, watchdog_s: float = 120.0):
    """Run ``work`` (a fit) on its own thread while the window keeps answering and counts the seconds.

    A two-camera fit at 30 fps stayed on "Fitting ..." for over 10 minutes on Ron's PC
    (2026-12-17) with no clue where it stood. Now the window stays live, Esc stops the
    run, and if fitting takes longer than ``watchdog_s`` the console gets a stack dump
    of every thread, so the place it is stuck can be read.
    """
    import faulthandler
    import threading

    box: dict = {}

    def run() -> None:
        try:
            box["ok"] = work()
        except BaseException as e:  # handed back to the caller below
            box["err"] = e

    start = time.perf_counter()
    try:
        faulthandler.dump_traceback_later(watchdog_s, exit=False)
        armed = True
    except (ValueError, OSError, RuntimeError):  # no usable stderr (tests, pythonw)
        armed = False
    t = threading.Thread(target=run, name="fit", daemon=True)
    t.start()
    try:
        shown = -1
        while t.is_alive():
            secs = int(time.perf_counter() - start)
            if secs != shown:
                display.message([f"Fitting ... {secs} s"])
                shown = secs
            if display.poll(100) == 27:
                raise Aborted()
    finally:
        if armed:
            faulthandler.cancel_dump_traceback_later()
    log(f"Fitting took {time.perf_counter() - start:.1f} s")
    if "err" in box:
        raise box["err"]
    return box["ok"]


def runs_dir() -> Path:
    d = data_home() / "calibrations"
    d.mkdir(parents=True, exist_ok=True)
    return d


CAMERA_KEYS = ("index", "backend", "width", "height", "fourcc")


def save_active(model: GazeModel, geom: ScreenGeometry, camera: dict, params: OneEuroParams, run_folder: Path | None,
                second: tuple[GazeModel, dict, list[float]] | None = None) -> Path:  # fmt: skip
    """Write calibration.json. ``second`` is the second camera's (model, camera info, weights)."""
    path = data_home() / CALIBRATION_FILE
    doc = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "screen": geom.to_dict(),
        "camera": {k: camera.get(k) for k in CAMERA_KEYS},
        "filter": params.to_dict(),
        "run": str(run_folder) if run_folder else None,
        "model": model.to_dict(),
    }
    if second is not None:
        m2, cam2, weights = second
        doc["second_camera"] = {"camera": {k: cam2.get(k) for k in CAMERA_KEYS}, "model": m2.to_dict(), "weights": weights}
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    (data_home() / CLICK_OFFSET_FILE).unlink(missing_ok=True)  # a new calibration starts with no correction
    return path


def load_second(path: Path | None = None) -> tuple[GazeModel, dict, list[float]] | None:
    """The second camera's (model, camera info, weights) when the calibration used two cameras."""
    path = path or data_home() / CALIBRATION_FILE
    if not path.exists():
        return None
    sc = json.loads(path.read_text(encoding="utf-8")).get("second_camera")
    if not sc:
        return None
    return GazeModel.from_dict(sc["model"]), sc["camera"], list(sc["weights"])


def load_active(path: Path | None = None) -> tuple[GazeModel, ScreenGeometry, dict, OneEuroParams]:
    path = path or data_home() / CALIBRATION_FILE
    if not path.exists():
        raise RuntimeError("No calibration yet. Run `wcg calibrate` first.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    return GazeModel.from_dict(doc["model"]), ScreenGeometry.from_dict(doc["screen"]), doc["camera"], OneEuroParams(**doc["filter"])


def check_match(saved_geom: ScreenGeometry, saved_cam: dict, geom: ScreenGeometry, cam_info: dict) -> list[str]:
    """Reasons the saved calibration does not fit the current setup (empty when it does)."""
    why = []
    if (saved_geom.width_px, saved_geom.height_px) != (geom.width_px, geom.height_px):
        why.append(f"screen is {geom.width_px}x{geom.height_px}, calibration was for {saved_geom.width_px}x{saved_geom.height_px}")
    if (saved_cam.get("width"), saved_cam.get("height")) != (cam_info.get("width"), cam_info.get("height")):
        why.append(f"camera gives {cam_info.get('width')}x{cam_info.get('height')}, calibration was made at {saved_cam.get('width')}x{saved_cam.get('height')}")
    return why


def check_second(saved: tuple | None, cam2_info: dict | None) -> list[str]:
    """Reasons the second camera does not fit the saved calibration (empty when it does)."""
    if saved is None and cam2_info is None:
        return []
    if saved is None:
        return ["a second camera is open, but the calibration was made with one camera"]
    if cam2_info is None:
        return ["the calibration was made with two cameras; open the second one too (--camera2)"]
    s = saved[1]
    if (s.get("width"), s.get("height")) != (cam2_info.get("width"), cam2_info.get("height")):
        return [f"second camera gives {cam2_info.get('width')}x{cam2_info.get('height')}, calibration was made at {s.get('width')}x{s.get('height')}"]
    return []


def _meta(geom: ScreenGeometry, timing: Timing, cam_info: dict, extra: dict | None = None, display=None) -> dict:
    m = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "window_rect": getattr(display, "rect", None),
        "screen": geom.to_dict(),
        "windows_scale_percent": windows_scale_percent(),
        "camera": cam_info,
        "timing": timing.to_dict(),
    }
    if extra:
        m.update(extra)
    return m


CAL_TEXT = [
    "Calibration: 28 dots, about 1 minute.",
    "Sit as you normally do, about 60 cm from the screen.",
    "Look at the centre of each dot until it moves on. Turn your head naturally for the edges.",
    "Blink normally.",
]
CAL_HEAD_TEXT = [
    "Calibration: 28 dots, then 4 short rounds of 9 dots with your head held turned. About 3 minutes.",
    "Sit as you normally do, about 60 cm from the screen.",
    "Look at the centre of each dot until it moves on. Turn your head naturally for the edges.",
    "Blink normally.",
]
CLICK_LINES = [
    "Each dot waits for you: once its ring has closed and you are looking at the centre,",
    "click the left mouse button (anywhere) or press SPACE. Take your time.",
]


def cal_text(head_moves: bool, click: bool) -> list[str]:
    lines = list(CAL_HEAD_TEXT if head_moves else CAL_TEXT)
    if click:
        lines[2] = "Look at the centre of each dot. Turn your head naturally for the edges."
        lines[3:3] = CLICK_LINES
        lines[0] = lines[0].replace("About 3 minutes.", "About 3 to 4 minutes.").replace("about 1 minute.", "about 1 to 2 minutes.")
    return lines


GLIDE_TEXT = [
    "Calibration: follow the red dot with your eyes. It glides from place to place and rests at each.",
    "Sit as you normally do, about 60 cm from the screen. Turn your head naturally for the edges.",
    "The screen changes brightness between rounds, so the tracker learns your eyes in each light.",
    "No clicking: the dot moves on by itself. Blink normally.",
]


def glide_text(head_moves: bool) -> list[str]:
    first = ("About 2 minutes: one round with your head free, then 4 short rounds with it held turned."
             if head_moves else "About 1 and a half minutes, in 3 rounds.")  # fmt: skip
    return [GLIDE_TEXT[0], first, *GLIDE_TEXT[1:]]


def glide_calibration(session: LiveSession, geom: ScreenGeometry, timing: Timing, head_moves: bool,
                      start_timeout_s: float | None = None) -> list[dict]:  # fmt: skip
    """Show the gliding calibration (targets.glide_plan) and return its target records."""
    display, loop = session.display, session.loop
    assert loop is not None
    shown: list[dict] = []
    try:
        for n, ph in enumerate(glide_plan(geom, head_moves)):
            display.background = ph.background
            if n == 0:
                wait_for_start(display, loop, glide_text(head_moves), start_timeout_s)
            elif ph.prompt:
                wait_for_start(display, loop, list(ph.prompt), start_timeout_s)
            else:
                display.message([f"Round {n + 1} of 3: keep following the dot."])
                end = time.monotonic() + timing.glide_intro_s
                while time.monotonic() < end:
                    if display.poll(30) == ESC:
                        raise Aborted()
            centre = (geom.width_px / 2.0, geom.height_px / 2.0) if n == 0 else None
            tag = {"head": ph.head, "phase": ph.name, "background": ph.background}
            shown += show_glide(display, loop, list(ph.targets), geom, timing, session.t0_ns, tag, start=centre)
    finally:
        display.background = 40
    return shown


def head_move_text(round_no: int, what: str, click: bool = False) -> list[str]:
    lines = [
        f"Head round {round_no} of {len(HEAD_MOVES)}: 9 dots, about 20 seconds.",
        what,
        "Hold your head there for the whole round. Follow the dots with your EYES only.",
    ]
    if click:
        lines.append("Click (or press SPACE) when you are looking at each dot.")
    return lines
VAL_TEXT = [
    "Accuracy check: 21 new dots, about 45 seconds.",
    "Look at the centre of each dot until it moves on. These dots move on by themselves: no clicking.",
]
FLASH_TEXT = [
    "Last step, 6 seconds: the screen will switch between dark and light grey a few times.",
    "Keep facing the screen. This times the camera's delay.",
]


def calibrate_and_validate(
    session: LiveSession,
    geom: ScreenGeometry,
    timing: Timing,
    params: OneEuroParams,
    flash: bool = True,
    log: Callable[[str], None] = print,
    start_timeout_s: float | None = None,
    head_moves: bool = True,
    click: bool = True,
    glide: bool = False,
) -> dict:
    """One calibration pass, a fit, then a scored validation pass with the fit live.

    With ``glide`` the calibration is the gliding dot on changing brightness
    (glide_calibration); ``click`` is then ignored. Otherwise, with ``head_moves``
    the natural 28-dot pass is followed by 4 rounds of 9 dots with the head held
    turned left, right, up and down, and with ``click`` each calibration dot waits
    for a click or Space. The validation dots stay timed either way.
    """
    loop = session.loop
    assert loop is not None
    if glide:
        click = False
        shown = glide_calibration(session, geom, timing, head_moves, start_timeout_s)
    else:
        wait_for_start(session.display, loop, cal_text(head_moves, click), start_timeout_s)
        shown = show_targets(session.display, loop, calibration_targets(geom), timing, session.t0_ns, {"head": "natural"}, click=click)
        if head_moves:
            for n, (name, what) in enumerate(HEAD_MOVES, start=1):
                wait_for_start(session.display, loop, head_move_text(n, what, click), start_timeout_s)
                shown += show_targets(session.display, loop, head_move_targets(geom, n, first=len(shown)), timing, session.t0_ns, {"head": name}, click=click)
    extra = {"head_moves": head_moves, "click_confirm": click, "calibration_style": "glide" if glide else ("click" if click else "timed")}
    meta = _meta(geom, timing, session.camera_info, extra, display=session.display)
    cal = make_run("calibration", loop, shown, meta, second_camera_info=session.camera2_info)
    cal.save(new_run_folder(runs_dir(), "calibration"))
    loop.stop()  # free the processor for fitting; new_loop() starts tracking again for the check
    session.display.message(["Fitting ..."])
    session.display.poll(1)
    rect = getattr(session.display, "rect", None)
    if rect and (rect[2], rect[3]) != (geom.width_px, geom.height_px):
        log(f"Warning: the window is {rect[2]}x{rect[3]}, not {geom.width_px}x{geom.height_px}; dots were scaled. "
            "Check Windows display scaling, or pass --screen-px.")  # fmt: skip
    if cal.second is not None:
        (model, model2), weights, reports = fit_while_showing(session.display, lambda: fit_dual(cal, geom), log)
        fit_report = {**reports["camera1"], "camera2": reports["camera2"], "weights": weights}
        log(f"Calibration fitted: camera 1 model {model.candidate} ({model.info['cv_median_deg']} deg), camera 2 model "
            f"{model2.candidate} ({model2.info['cv_median_deg']} deg), weights {weights[0]:.2f}/{weights[1]:.2f}")  # fmt: skip
        active = save_active(model, geom, session.camera_info, params, cal.folder, second=(model2, session.camera2_info or {}, weights))
        est = DualEstimator((model, model2), weights, geom, params)
    else:
        model, fit_report = fit_while_showing(session.display, lambda: fit_from_run(cal, geom), log)
        log(f"Calibration fitted: model {model.candidate}, cross-validated median error {model.info['cv_median_deg']} deg")
        active = save_active(model, geom, session.camera_info, params, cal.folder)
        est = GazeEstimator(model, geom, params)

    session.new_loop(est)
    val = validate(session, geom, timing, flash, start_timeout_s)
    if cal.second is not None:
        result = evaluate_dual(val, (model, model2), weights, geom, params)
    else:
        result = evaluate_run(val, model, geom, params)
    return {"calibration": {"run": str(cal.folder), "active": str(active), **fit_report}, "validation": {"run": str(val.folder), **result}}


def validate(session: LiveSession, geom: ScreenGeometry, timing: Timing, flash: bool, start_timeout_s: float | None = None) -> RunData:
    loop = session.loop
    assert loop is not None
    wait_for_start(session.display, loop, VAL_TEXT, start_timeout_s)
    shown = show_targets(session.display, loop, validation_targets(geom), timing, session.t0_ns)
    events = None
    if flash:
        session.display.message(FLASH_TEXT)
        end = time.perf_counter() + 3.0
        while time.perf_counter() < end:
            if session.display.poll(30) == 27:
                raise Aborted()
        events = flash_test(session.display, loop, session.t0_ns)
    val = make_run("validation", loop, shown, _meta(geom, timing, session.camera_info, display=session.display), flash=events,
                   second_camera_info=session.camera2_info)  # fmt: skip
    val.save(new_run_folder(runs_dir(), "validation"))
    return val


def open_session(cfg: CameraConfig, geom: ScreenGeometry, estimator, display: Display | None, camera=None, tracker=None,
                 cfg2: CameraConfig | None = None, camera2=None) -> LiveSession:  # fmt: skip
    """One camera, or two when ``cfg2`` (or a ready ``camera2``) is given."""
    cam = camera or Camera(cfg, mode="latest")
    cam2 = camera2 or (Camera(cfg2, mode="latest") if cfg2 is not None else None)
    return LiveSession(cam, display or OpenCvDisplay(geom), estimator, tracker, cam2=cam2)


def start_click_correction(est, geom: ScreenGeometry, display: Display | None = None, offset_file: Path | None = None):
    """Attach click correction to a live estimator; returns (adapter, click poller or None).

    On Windows every left click anywhere on the screen teaches it. Elsewhere only
    clicks in our own window do (display.on_click). The correction starts from
    the one saved for the current calibration, if any.
    """
    from webcamgaze.adapt import ClickAdapter, GlobalClicks

    offset_file = offset_file or data_home() / CLICK_OFFSET_FILE
    adapter = ClickAdapter(geom, ClickAdapter.load_offset(offset_file))
    est.adapter = adapter
    poller = None
    if GlobalClicks.available():
        poller = GlobalClicks(adapter.click)
        poller.start()
    elif display is not None and hasattr(display, "on_click"):
        display.on_click = adapter.click
    return adapter, poller


def stop_click_correction(adapter, poller, offset_file: Path | None = None) -> dict:
    if poller is not None:
        poller.stop()
    adapter.save(offset_file or data_home() / CLICK_OFFSET_FILE)
    return {**adapter.offset.to_dict(), "clicks": len(adapter.clicks)}


def live_view(session: LiveSession, seconds: float | None = None, adapt: bool = True) -> dict:
    """Full-screen view of the live gaze point (red), corrected by your clicks unless adapt is False."""
    loop = session.loop
    assert loop is not None and session.estimator is not None
    est = session.estimator
    adapter, poller = start_click_correction(est, est.geom, session.display) if adapt else (None, None)
    start = time.perf_counter()
    n = 0
    try:
        while seconds is None or time.perf_counter() - start < seconds:
            rec = loop.latest
            pts = []
            line = "Looking for your face ..."
            if rec is not None and rec.face and rec.gaze is not None:
                pts.append((rec.gaze[0], rec.gaze[1], (60, 60, 235), 18))
                pts.append((rec.gaze[0], rec.gaze[1], (200, 200, 200), 115))  # 3 deg circle at centre scale
                line = "Red dot: your gaze. Circle: 3 degrees. Esc to stop." + ("  (blink)" if rec.blink else "")
            lines = [line]
            if adapter is not None:
                o = adapter.offset
                lines.append(f"Click where you look to correct it: {o.accepted} clicks used, {o.ignored} ignored, "
                             f"shift {o.shift[0]:+.1f}/{o.shift[1]:+.1f} deg, scale {o.gain[0]:.2f}/{o.gain[1]:.2f}")  # fmt: skip
            session.display.dot(pts, lines)
            n += 1
            if session.display.poll(15) == 27:
                break
            if loop.error:
                raise RuntimeError(f"tracking stopped: {loop.error}")
    finally:
        corr = stop_click_correction(adapter, poller) if adapter is not None else None
        if adapter is not None:
            est.adapter = None
    return {"frames_drawn": n, "estimator": est.model.candidate, "click_correction": corr}


def refit(cal_folder: Path, val_folders: list[Path], geom: ScreenGeometry | None, params: OneEuroParams) -> dict:
    """Fit again from a saved calibration run and score saved validation runs, offline."""
    t0 = time.perf_counter()
    cal = RunData.load(cal_folder)
    load_s = round(time.perf_counter() - t0, 2)
    geom = geom or ScreenGeometry.from_dict(cal.meta["screen"])
    if cal.second is not None:
        models, weights, reports = fit_dual(cal, geom)
        model = models[0]
        report = {**reports["camera1"], "camera2": reports["camera2"], "weights": weights}
    else:
        model, report = fit_from_run(cal, geom)
    out = {"calibration": {"run": str(cal_folder), **report, "cv_scores": model.info["cv_scores"], "load_s": load_s}, "validations": []}
    results = []
    for vf in val_folders:
        run = RunData.load(vf)
        if cal.second is not None and run.second is not None:
            r = evaluate_dual(run, models, weights, geom, params)
        else:
            r = evaluate_run(run, model, geom, params)
        results.append(r)
        out["validations"].append({"run": str(vf), **r})
    if len(results) >= 2:
        out["w6"] = drift(results[0], results[-1], minutes=float("nan"))
    return out


# ---------------------------------------------------------------- Beam Eye Tracker

BEAM_STATUS = ("Beam is tracking you. Press SPACE to agree and start, Esc to stop (nothing is kept).",
               "Waiting for Beam to track you ... Is the Beam app open, with tracking on? (Esc to stop)")  # fmt: skip


def beam_text(folder: Path) -> list[str]:
    return [
        "Beam accuracy check: 21 dots, about 45 seconds. Gaze comes from Beam Eye Tracker by Eyeware.",
        "Keep the Beam app open and calibrated. Look at the centre of each dot until it moves on: no clicking.",
        f"Recorded on this PC only, in {folder}: Beam's gaze point and confidence per sample, no images.",
        "A red REC mark shows while it records. Nothing is sent anywhere. Delete the folder to remove it.",
        "Beam is not a medical device.",
    ]


def beam_validate(display: Display, api, sdk, geom: ScreenGeometry, timing: Timing, min_conf: int = 2, start_timeout_s: float | None = None) -> tuple[RunData, dict]:
    """One timed 21-dot pass scored on Beam's gaze point (W3, W4; Beam timing in place of W5).

    Recording starts only after Space on a screen that says what is kept; Esc
    before or during the pass keeps nothing.
    """
    from webcamgaze.beam import BeamLoop, sdk_version
    from webcamgaze.evaluate import evaluate_beam_run

    rect = tuple(display.rect) if getattr(display, "rect", None) else (0, 0, geom.width_px, geom.height_px)
    t0 = time.perf_counter_ns()
    loop = BeamLoop(api, sdk, t0, rect, (geom.width_px, geom.height_px), min_conf)
    loop.start()
    try:
        wait_for_start(display, loop, beam_text(runs_dir()), start_timeout_s, BEAM_STATUS)
        display.rec_mark = "REC Beam"
        shown = show_targets(display, loop, validation_targets(geom), timing, t0)
    finally:
        display.rec_mark = None
        loop.stop()
    source = {"source": "beam", "sdk_version": sdk_version(api), "samples_received": loop.received}
    meta = _meta(geom, timing, source, {"source": "beam", "min_confidence": min_conf, "beam_rect": list(rect)}, display=display)
    run = make_run("validation", loop, shown, meta)
    run.save(new_run_folder(runs_dir(), "beam-validation"))
    return run, evaluate_beam_run(run, geom, min_conf)


def beam_live(display: Display, api, sdk, geom: ScreenGeometry, seconds: float | None = None) -> dict:
    """Full-screen view of Beam's gaze point. Nothing is recorded."""
    from webcamgaze.beam import BeamLoop

    rect = tuple(display.rect) if getattr(display, "rect", None) else (0, 0, geom.width_px, geom.height_px)
    loop = BeamLoop(api, sdk, time.perf_counter_ns(), rect, (geom.width_px, geom.height_px), min_conf=1)
    loop.start()
    n = 0
    start = time.perf_counter()
    try:
        while seconds is None or time.perf_counter() - start < seconds:
            if loop.error:
                raise RuntimeError(f"Beam stopped: {loop.error}")
            rec = loop.latest
            pts, line = [], "Waiting for Beam to track you ... (Esc to stop)"
            if rec is not None and rec.gaze is not None:
                pts = [(rec.gaze[0], rec.gaze[1], (60, 60, 235), 18), (rec.gaze[0], rec.gaze[1], (200, 200, 200), 115)]
                line = f"Red dot: Beam's gaze point (confidence {rec.conf} of 3). Circle: 3 degrees. Esc to stop."
            display.dot(pts, [line])
            n += 1
            if display.poll(15) == 27:
                break
    finally:
        loop.stop()
    return {"frames_drawn": n, "samples_received": loop.received}


def beam_check(api, sdk, geom: ScreenGeometry, seconds: float = 5.0) -> dict:
    """Connect and listen for a few seconds, without a window and without recording."""
    from webcamgaze.beam import BeamLoop, sdk_version

    loop = BeamLoop(api, sdk, time.perf_counter_ns(), (0, 0, geom.width_px, geom.height_px), (geom.width_px, geom.height_px), min_conf=1)
    loop.start()
    time.sleep(seconds)
    loop.stop()
    last = loop.latest
    return {
        "sdk_version": sdk_version(api),
        "seconds": seconds,
        "samples": loop.received,
        "samples_per_s": round(loop.received / seconds, 1),
        "last_confidence": None if last is None else last.conf,
        "last_point_px": None if last is None or last.bounded is None else [round(v) for v in last.bounded],
        "error": loop.error,
    }


# ---------------------------------------------------------------- GazePointer (GazeFlow)

GP_STATUS = ("GazePointer is sending gaze. Press SPACE to agree and start, Esc to stop (nothing is kept).",
             "Waiting for gaze from GazePointer ... Is it running and calibrated? (Esc to stop)")  # fmt: skip


def gazepointer_text(folder: Path) -> list[str]:
    return [
        "GazePointer accuracy check: 21 dots, about 45 seconds. Gaze comes from the GazePointer app.",
        "Keep GazePointer running and calibrated. Look at the centre of each dot until it moves on: no clicking.",
        f"Recorded on this PC only, in {folder}: GazePointer's gaze point and head position per sample, no images.",
        "A red REC mark shows while it records. Nothing is sent anywhere. Delete the folder to remove it.",
    ]


def _gp_loop(client, geom: ScreenGeometry, rect, scale: float | None):
    from webcamgaze.gazepointer import GazePointerLoop

    pct = windows_scale_percent() or 100
    return GazePointerLoop(client, time.perf_counter_ns(), rect, (geom.width_px, geom.height_px), scale, pct / 100.0)


def gazepointer_validate(display: Display, client, geom: ScreenGeometry, timing: Timing, coords: str = "auto",
                         start_timeout_s: float | None = None) -> tuple[RunData, dict]:  # fmt: skip
    """One timed 21-dot pass scored on GazePointer's gaze point (W3, W4; its timing in place of W5)."""
    from webcamgaze.evaluate import evaluate_gazepointer_run

    rect = tuple(display.rect) if getattr(display, "rect", None) else (0, 0, geom.width_px, geom.height_px)
    pct = windows_scale_percent() or 100
    loop = _gp_loop(client, geom, rect, {"auto": None, "physical": 1.0, "logical": pct / 100.0}[coords])
    t0 = loop.t0_ns
    loop.start()
    try:
        wait_for_start(display, loop, gazepointer_text(runs_dir()), start_timeout_s, GP_STATUS)
        display.rec_mark = "REC GazePointer"
        shown = show_targets(display, loop, validation_targets(geom), timing, t0)
    finally:
        display.rec_mark = None
        loop.stop()
    source = {"source": "gazepointer", "reply": (client.reply or "").strip()[:80], "samples_received": loop.received}
    extra = {"source": "gazepointer", "min_confidence": 3, "beam_rect": list(rect), "gp_coords": coords,
             "gp_cursor_scale": loop.scale if loop.auto else None}  # fmt: skip
    meta = _meta(geom, timing, source, extra, display=display)
    run = make_run("validation", loop, shown, meta)
    run.save(new_run_folder(runs_dir(), "gazepointer-validation"))
    return run, evaluate_gazepointer_run(run, geom, coords)


def gazepointer_live(display: Display, client, geom: ScreenGeometry, seconds: float | None = None, coords: str = "auto") -> dict:
    """Full-screen view of GazePointer's gaze point. Nothing is recorded."""
    rect = tuple(display.rect) if getattr(display, "rect", None) else (0, 0, geom.width_px, geom.height_px)
    pct = windows_scale_percent() or 100
    loop = _gp_loop(client, geom, rect, {"auto": None, "physical": 1.0, "logical": pct / 100.0}[coords])
    loop.start()
    n = 0
    start = time.perf_counter()
    try:
        while seconds is None or time.perf_counter() - start < seconds:
            if loop.error:
                raise RuntimeError(f"GazePointer stopped: {loop.error}")
            rec = loop.latest
            pts, line = [], "Waiting for gaze from GazePointer ... (Esc to stop)"
            if rec is not None and rec.gaze is not None:
                pts = [(rec.gaze[0], rec.gaze[1], (60, 60, 235), 18), (rec.gaze[0], rec.gaze[1], (200, 200, 200), 115)]
                line = f"Red dot: GazePointer's gaze point (x{loop.current_scale():g} pixels). Circle: 3 degrees. Esc to stop."
            display.dot(pts, [line])
            n += 1
            if display.poll(15) == 27:
                break
    finally:
        loop.stop()
    return {"frames_drawn": n, "samples_received": loop.received, "scale": loop.current_scale()}


def gazepointer_check(client, geom: ScreenGeometry, seconds: float = 5.0) -> dict:
    """Connect and listen for a few seconds, without a window and without recording."""
    pct = windows_scale_percent() or 100
    loop = _gp_loop(client, geom, (0, 0, geom.width_px, geom.height_px), None)
    loop.start()
    time.sleep(seconds)
    loop.stop()
    with loop._lock:
        last = loop.latest
    return {
        "reply": (client.reply or "").strip()[:80],
        "seconds": seconds,
        "samples": loop.received,
        "samples_per_s": round(loop.received / seconds, 1),
        "last_raw_gaze": None if last is None or last.raw is None else [round(v, 1) for v in last.raw],
        "last_head": None if last is None else [round(v, 3) for v in last.head],
        "windows_scale_percent": pct,
        "cursor_pairs": len(loop.pairs),
        "coords_guess": None if not loop.auto or loop.scale is None else ("physical" if loop.scale == 1.0 else "logical"),
        "error": loop.error,
    }
