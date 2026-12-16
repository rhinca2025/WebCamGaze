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
from webcamgaze.evaluate import drift, evaluate_run, fit_from_run
from webcamgaze.filters import OneEuroParams
from webcamgaze.gazemodel import GazeModel
from webcamgaze.paths import data_home
from webcamgaze.run import GazeEstimator, LiveSession, RunData, Timing, flash_test, make_run, new_run_folder, show_targets, wait_for_start
from webcamgaze.screen import ScreenGeometry, windows_scale_percent
from webcamgaze.targets import HEAD_MOVES, Aborted, Display, OpenCvDisplay, calibration_targets, head_move_targets, validation_targets

CALIBRATION_FILE = "calibration.json"


def runs_dir() -> Path:
    d = data_home() / "calibrations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_active(model: GazeModel, geom: ScreenGeometry, camera: dict, params: OneEuroParams, run_folder: Path | None) -> Path:
    path = data_home() / CALIBRATION_FILE
    doc = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "screen": geom.to_dict(),
        "camera": {k: camera.get(k) for k in ("index", "backend", "width", "height", "fourcc")},
        "filter": params.to_dict(),
        "run": str(run_folder) if run_folder else None,
        "model": model.to_dict(),
    }
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return path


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
) -> dict:
    """One calibration pass, a fit, then a scored validation pass with the fit live.

    With ``head_moves`` the natural 28-dot pass is followed by 4 rounds of 9 dots
    with the head held turned left, right, up and down. With ``click`` each
    calibration dot waits for a click or Space; the validation dots stay timed.
    """
    loop = session.loop
    assert loop is not None
    wait_for_start(session.display, loop, cal_text(head_moves, click), start_timeout_s)
    shown = show_targets(session.display, loop, calibration_targets(geom), timing, session.t0_ns, {"head": "natural"}, click=click)
    if head_moves:
        for n, (name, what) in enumerate(HEAD_MOVES, start=1):
            wait_for_start(session.display, loop, head_move_text(n, what, click), start_timeout_s)
            shown += show_targets(session.display, loop, head_move_targets(geom, n, first=len(shown)), timing, session.t0_ns, {"head": name}, click=click)
    meta = _meta(geom, timing, session.camera_info, {"head_moves": head_moves, "click_confirm": click}, display=session.display)
    cal = make_run("calibration", loop, shown, meta)
    cal.save(new_run_folder(runs_dir(), "calibration"))
    session.display.message(["Fitting ..."])
    session.display.poll(1)
    rect = getattr(session.display, "rect", None)
    if rect and (rect[2], rect[3]) != (geom.width_px, geom.height_px):
        log(f"Warning: the window is {rect[2]}x{rect[3]}, not {geom.width_px}x{geom.height_px}; dots were scaled. "
            "Check Windows display scaling, or pass --screen-px.")  # fmt: skip
    model, fit_report = fit_from_run(cal, geom)
    log(f"Calibration fitted: model {model.candidate}, cross-validated median error {model.info['cv_median_deg']} deg")
    active = save_active(model, geom, session.camera_info, params, cal.folder)

    est = GazeEstimator(model, geom, params)
    loop = session.new_loop(est)
    val = validate(session, geom, timing, flash, start_timeout_s)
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
    val = make_run("validation", loop, shown, _meta(geom, timing, session.camera_info, display=session.display), flash=events)
    val.save(new_run_folder(runs_dir(), "validation"))
    return val


def open_session(cfg: CameraConfig, geom: ScreenGeometry, estimator: GazeEstimator | None, display: Display | None, camera=None, tracker=None) -> LiveSession:
    cam = camera or Camera(cfg, mode="latest")
    return LiveSession(cam, display or OpenCvDisplay(geom), estimator, tracker)


def live_view(session: LiveSession, seconds: float | None = None) -> dict:
    """Full-screen view of the live gaze point (red) and the unfiltered estimate (grey)."""
    loop = session.loop
    assert loop is not None and session.estimator is not None
    est = session.estimator
    start = time.perf_counter()
    n = 0
    while seconds is None or time.perf_counter() - start < seconds:
        rec = loop.latest
        pts = []
        line = "Looking for your face ..."
        if rec is not None and rec.face and rec.gaze is not None:
            pts.append((rec.gaze[0], rec.gaze[1], (60, 60, 235), 18))
            pts.append((rec.gaze[0], rec.gaze[1], (200, 200, 200), 115))  # 3 deg circle at centre scale
            line = "Red dot: your gaze. Circle: 3 degrees. Esc to stop." + ("  (blink)" if rec.blink else "")
        session.display.dot(pts, [line])
        n += 1
        if session.display.poll(15) == 27:
            break
        if loop.error:
            raise RuntimeError(f"tracking stopped: {loop.error}")
    return {"frames_drawn": n, "estimator": est.model.candidate}


def refit(cal_folder: Path, val_folders: list[Path], geom: ScreenGeometry | None, params: OneEuroParams) -> dict:
    """Fit again from a saved calibration run and score saved validation runs, offline."""
    cal = RunData.load(cal_folder)
    geom = geom or ScreenGeometry.from_dict(cal.meta["screen"])
    model, report = fit_from_run(cal, geom)
    out = {"calibration": {"run": str(cal_folder), **report, "cv_scores": model.info["cv_scores"]}, "validations": []}
    results = []
    for vf in val_folders:
        r = evaluate_run(RunData.load(vf), model, geom, params)
        results.append(r)
        out["validations"].append({"run": str(vf), **r})
    if len(results) >= 2:
        out["w6"] = drift(results[0], results[-1], minutes=float("nan"))
    return out
