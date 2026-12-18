"""Fit a calibration from a saved run and score a validation run (gates W3 to W6).

  W3  accuracy: median angular error of the filtered gaze on held-out targets,
      3.0 deg or less in the central third of the screen, 4.5 deg or less in
      the outer thirds
  W4  precision: post-filter RMS jitter around each target's own mean, median
      over targets, 1.0 deg or less
  W5  latency: frame capture to gaze sample, 80 ms or less at p95
  W6  drift: median error grows 1.0 deg or less between a validation right
      after calibration and one 15 minutes later

Errors are measured per frame, only while the target was held still (the
sampling window), and never on blink frames.
"""

from __future__ import annotations

import math
import time

import numpy as np

from webcamgaze.filters import BlinkHold, OneEuro2D, OneEuroParams
from webcamgaze.gazemodel import GazeModel, angular_errors, clean_samples, fit_model
from webcamgaze.run import RunData
from webcamgaze.screen import ScreenGeometry

W3_CENTRE_DEG = 3.0
W3_OUTER_DEG = 4.5
W4_JITTER_DEG = 1.0
W5_P95_MS = 80.0
W6_DRIFT_DEG = 1.0


def _r(v: float, n: int = 2) -> float | None:
    return None if v is None or not math.isfinite(v) else round(float(v), n)


def _window_labels(run: RunData) -> np.ndarray:
    """Target index for frames inside a sampling window, -1 elsewhere."""
    t = np.array([f["t_ms"] for f in run.frames], dtype=np.float64)
    lab = np.full(len(t), -1, dtype=np.int64)
    for k, tg in enumerate(run.targets):
        end = tg.get("t_sample_end_ms", tg["t_off_ms"])  # click-confirmed dots end before the click
        lab[(t >= tg["t_sample_ms"]) & (t < end)] = k
    return lab


def target_angles(run: RunData, geom: ScreenGeometry) -> np.ndarray:
    return np.array([geom.to_deg(tg["x"], tg["y"]) for tg in run.targets], dtype=np.float64)


def eye_width_px(run: RunData) -> float:
    """Median eye width (corner to corner, both eyes) in camera pixels.

    The tracker's accuracy depends on how many pixels the eyes cover, so this
    is the number to compare between cameras and camera positions.
    """
    from webcamgaze.features import EYE_L, EYE_R, NUM_LANDMARKS

    w, h = run.meta["frame_size"]
    raw = run.landmarks[run.landmarks[:, 0] > 0.5] if len(run.landmarks) else run.landmarks
    if not len(raw):
        return math.nan
    lm = raw[:, 1 : 1 + NUM_LANDMARKS * 3].reshape(-1, NUM_LANDMARKS, 3)[:, :, :2] * np.array([w, h])
    widths = [np.linalg.norm(lm[:, e[0]] - lm[:, e[1]], axis=1) for e in (EYE_R, EYE_L)]
    return float(np.median(np.concatenate(widths)))


def fit_from_run(run: RunData, geom: ScreenGeometry, only: tuple[str, ...] | None = None) -> tuple[GazeModel, dict]:
    t0 = time.perf_counter()
    feats, face = run.features()
    t1 = time.perf_counter()
    lab = _window_labels(run)
    use = face & (lab >= 0)
    x, g = feats[use], lab[use]
    keep = clean_samples(x, g)  # a gliding dot's records each hold a frame or two, too few to be pruned
    angles = target_angles(run, geom)
    # Gliding calibration: hold out each stop with the glide that arrives at it, and measure
    # the cross-validated error on the stops only (a glide frame's label is looser).
    group = np.array([tg.get("group", k) for k, tg in enumerate(run.targets)], dtype=np.int64)
    still = np.array([tg.get("kind") != "glide" for tg in run.targets], dtype=bool)
    gk = g[keep]
    model = fit_model(x[keep], angles[gk], group[gk], geom.distance_cm, only=only, score=still[gk])
    t2 = time.perf_counter()
    report = {
        "frames_total": len(run.frames),
        "frames_in_windows": int((lab >= 0).sum()),
        "frames_with_face": int(use.sum()),
        "frames_used": int(keep.sum()),
        **({"frames_gliding": int((~still[gk]).sum())} if not still.all() else {}),
        "eye_width_px": _r(eye_width_px(run), 1),
        "model": model.candidate,
        "alpha": model.alpha,
        "cv_median_deg": model.info["cv_median_deg"],
        "fit_median_deg": model.info["fit_median_deg"],
        "seconds": {"features": _r(t1 - t0, 2), "fit": _r(t2 - t1, 2)},
    }
    return model, report


def predict_run(run: RunData, model: GazeModel, params: OneEuroParams | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw and filtered (h, v) per frame, as the live estimator would give them.

    Returns (raw, filtered, valid); invalid rows (no face, blink before any
    estimate) are NaN.
    """
    feats, face = run.features()
    n = len(feats)
    raw = np.full((n, 2), np.nan)
    filt = np.full((n, 2), np.nan)
    valid = np.zeros(n, dtype=bool)
    if face.any():
        raw[face] = model.predict(feats[face])
    f = OneEuro2D(params)
    hold = BlinkHold()
    last = None
    for i in range(n):
        if not face[i]:
            continue
        t_s = run.frames[i]["t_ms"] / 1000.0
        if hold(model.is_blink(feats[i]), t_s):
            if last is not None:
                filt[i] = last
            continue
        last = f(raw[i, 0], raw[i, 1], t_s)
        filt[i] = last
        valid[i] = True
    return raw, filt, valid


def _view_estimates(run: RunData, model: GazeModel) -> tuple[np.ndarray, np.ndarray]:
    """Unfiltered (h, v) per frame and where it exists (face found, not in or just after a blink)."""
    feats, face = run.features()
    raw = np.full((len(feats), 2), np.nan)
    ok = face.copy()
    hold = BlinkHold()
    if face.any():
        raw[face] = model.predict(feats[face])
        for i in np.flatnonzero(face):
            ok[i] = not hold(model.is_blink(feats[i]), run.frames[i]["t_ms"] / 1000.0)
    return raw, ok


def predict_dual(run: RunData, models: tuple[GazeModel, GazeModel], weights: list[float], params: OneEuroParams | None = None,
                 max_dt_ms: float = 50.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Both cameras' estimates averaged per first-camera frame, then filtered, as DualEstimator does live.

    For each first-camera frame the second camera's frame nearest in time, within
    ``max_dt_ms``, is paired with it. Live, the newest second-camera estimate is
    used instead, which can only be older; the difference is a frame at most.
    """
    from webcamgaze.run import fuse

    assert run.second is not None
    r0, ok0 = _view_estimates(run, models[0])
    r1, ok1 = _view_estimates(run.second, models[1])
    t0 = np.array([f["t_ms"] for f in run.frames], dtype=np.float64)
    t1 = np.array([f["t_ms"] for f in run.second.frames], dtype=np.float64)
    n = len(t0)
    raw = np.full((n, 2), np.nan)
    filt = np.full((n, 2), np.nan)
    valid = np.zeros(n, dtype=bool)
    f = OneEuro2D(params)
    last = None
    for i in range(n):
        second = None
        if len(t1):
            j = int(np.argmin(np.abs(t1 - t0[i])))
            if abs(t1[j] - t0[i]) <= max_dt_ms and ok1[j]:
                second = (r1[j, 0], r1[j, 1])
        first = (r0[i, 0], r0[i, 1]) if ok0[i] else None
        hv = fuse([first, second], weights)
        if hv is None:
            if last is not None:
                filt[i] = last
            continue
        raw[i] = hv
        last = f(hv[0], hv[1], t0[i] / 1000.0)
        filt[i] = last
        valid[i] = True
    return raw, filt, valid


def fit_dual(run: RunData, geom: ScreenGeometry) -> tuple[tuple[GazeModel, GazeModel], list[float], dict]:
    """One calibration per camera on the same dots, and the weights to average them."""
    from webcamgaze.run import fusion_weights

    assert run.second is not None
    m0, rep0 = fit_from_run(run, geom)
    m1, rep1 = fit_from_run(run.second, geom)
    weights = fusion_weights([m0.info["cv_median_deg"], m1.info["cv_median_deg"]])
    return (m0, m1), weights, {"camera1": rep0, "camera2": rep1, "weights": weights}


def _view_summary(r: dict) -> dict:
    return {"centre_deg": r["w3"]["centre"]["median_deg"], "outer_deg": r["w3"]["outer"]["median_deg"],
            "all_deg": r["w3"]["all_median_deg"], "jitter_deg": r["w4"]["median_rms_deg"], "w3_pass": r["w3"]["pass"],
            "w4_pass": r["w4"]["pass"]}  # fmt: skip


def evaluate_dual(run: RunData, models: tuple[GazeModel, GazeModel], weights: list[float], geom: ScreenGeometry,
                  params: OneEuroParams | None = None) -> dict:  # fmt: skip
    """Scores of the averaged gaze (W3 to W5, as for one camera), and each camera alone for comparison."""
    assert run.second is not None
    raw, filt, valid = predict_dual(run, models, weights, params)
    out = score_gaze(run, geom, raw, filt, valid)
    out["w3_adapted"] = adapted_w3(run, geom, filt, valid)
    out["w5"] = latency(run)
    out["w5"]["dot_arrival_ms"] = dot_arrival(run, geom, filt, valid)
    if run.meta.get("flash"):
        out["flash"] = flash_latency(run)
    alone = [evaluate_run(run, models[0], geom, params), evaluate_run(run.second, models[1], geom, params)]
    out["cameras"] = {
        "weights": weights,
        "camera1_alone": _view_summary(alone[0]),
        "camera2_alone": _view_summary(alone[1]),
        "camera2_fps": alone[1]["w5"].get("fps"),
        "camera2_tracker_ms": alone[1]["w5"].get("tracker_ms"),
    }
    return out


def _jitter(hv: np.ndarray) -> float:
    if len(hv) < 3:
        return math.nan
    return float(np.sqrt(np.mean(np.sum((hv - hv.mean(axis=0)) ** 2, axis=1))))


def evaluate_run(run: RunData, model: GazeModel, geom: ScreenGeometry, params: OneEuroParams | None = None) -> dict:
    raw, filt, valid = predict_run(run, model, params)
    out = score_gaze(run, geom, raw, filt, valid)
    out["w3_adapted"] = adapted_w3(run, geom, filt, valid)
    out["w5"] = latency(run)
    out["w5"]["dot_arrival_ms"] = dot_arrival(run, geom, filt, valid)
    if run.meta.get("flash"):
        out["flash"] = flash_latency(run)
    return out


def score_gaze(run: RunData, geom: ScreenGeometry, raw: np.ndarray, filt: np.ndarray, valid: np.ndarray) -> dict:
    """W3 and W4 from per-frame gaze in degrees, whatever produced it."""
    lab = _window_labels(run)
    angles = target_angles(run, geom)
    ppd = geom.px_per_deg_centre()
    points = []
    pooled = {"centre": [], "outer": []}
    pooled_raw = {"centre": [], "outer": []}
    signed = {"centre": [], "outer": []}
    jitters = []
    window_frames = 0
    for k, tg in enumerate(run.targets):
        inwin = lab == k
        window_frames += int(inwin.sum())
        m = inwin & valid
        region = geom.region(tg["x"])
        row = {"i": tg["i"], "x": round(tg["x"]), "y": round(tg["y"]), "region": region, "frames": int(m.sum())}
        if m.sum() >= 3:
            e = angular_errors(filt[m], np.repeat(angles[k][None, :], m.sum(), 0), geom.distance_cm)
            er = angular_errors(raw[m], np.repeat(angles[k][None, :], m.sum(), 0), geom.distance_cm)
            j = _jitter(filt[m])
            pooled[region].append(e)
            pooled_raw[region].append(er)
            signed[region].append(filt[m] - angles[k])
            jitters.append(j)
            row.update(median_deg=_r(np.median(e)), raw_median_deg=_r(np.median(er)), jitter_deg=_r(j),
                       bias_h_deg=_r(np.median(filt[m, 0] - angles[k][0])), bias_v_deg=_r(np.median(filt[m, 1] - angles[k][1])))  # fmt: skip
        points.append(row)

    def med(lst):
        return float(np.median(np.concatenate(lst))) if lst else math.nan

    regions = {}
    for reg in ("centre", "outer"):
        e = med(pooled[reg])
        s = np.concatenate(signed[reg]) if signed[reg] else np.zeros((0, 2))
        regions[reg] = {
            "median_deg": _r(e),
            "median_px_at_centre_scale": _r(e * ppd, 0),
            "raw_median_deg": _r(med(pooled_raw[reg])),
            "p80_deg": _r(float(np.percentile(np.concatenate(pooled[reg]), 80))) if pooled[reg] else None,
            "bias_h_deg": _r(np.median(s[:, 0])) if len(s) else None,
            "bias_v_deg": _r(np.median(s[:, 1])) if len(s) else None,
            "points": len(pooled[reg]),
        }
    all_err = med(pooled["centre"] + pooled["outer"])
    jitter = float(np.median(jitters)) if jitters else math.nan
    used = int(sum(len(x) for x in pooled["centre"] + pooled["outer"]))
    w3 = {
        "pass": bool(regions["centre"]["median_deg"] is not None and regions["centre"]["median_deg"] <= W3_CENTRE_DEG
                     and regions["outer"]["median_deg"] is not None and regions["outer"]["median_deg"] <= W3_OUTER_DEG),
        "centre": regions["centre"],
        "outer": regions["outer"],
        "all_median_deg": _r(all_err),
        "frames_used": used,
        "frames_in_windows": window_frames,
        "limits_deg": {"centre": W3_CENTRE_DEG, "outer": W3_OUTER_DEG},
    }  # fmt: skip
    w4 = {
        "pass": bool(math.isfinite(jitter) and jitter <= W4_JITTER_DEG),
        "median_rms_deg": _r(jitter),
        "worst_rms_deg": _r(max(jitters)) if jitters else None,
        "limit_deg": W4_JITTER_DEG,
    }
    return {"w3": w3, "w4": w4, "points": points, "px_per_deg_centre": _r(ppd, 1)}


def dot_arrival(run: RunData, geom: ScreenGeometry, hv: np.ndarray, valid: np.ndarray, within_deg: float = 5.0) -> dict:
    """Time from a dot appearing to the gaze point first coming within ``within_deg`` of it.

    Includes your own eye's reaction (a saccade usually starts 150 to 250 ms after
    a dot appears), so it is not the tracker's delay; it compares sources fairly.
    Dots where the gaze was already near (consecutive dots close together) are skipped.
    """
    t = np.array([f["t_ms"] for f in run.frames], dtype=np.float64)
    angles = target_angles(run, geom)
    out = []
    for k, tg in enumerate(run.targets):
        m = valid & (t >= tg["t_on_ms"]) & (t < tg["t_off_ms"])
        idx = np.flatnonzero(m)
        if len(idx) < 3:
            continue
        e = angular_errors(hv[idx], np.repeat(angles[k][None, :], len(idx), 0), geom.distance_cm)
        if e[0] <= within_deg:
            continue
        hit = np.flatnonzero(e <= within_deg)
        if len(hit):
            out.append(t[idx[hit[0]]] - tg["t_on_ms"])
    if not out:
        return {"dots": 0}
    a = np.array(out)
    return {"dots": len(a), "within_deg": within_deg, "p50": _r(np.median(a)), "p95": _r(np.percentile(a, 95))}


def evaluate_beam_run(run: RunData, geom: ScreenGeometry, min_conf: int = 2, params: OneEuroParams | None = None) -> dict:
    """W3 and W4 on Beam's gaze point as Beam gives it, plus Beam's timing in place of W5.

    ``with_one_euro`` repeats W3 and W4 after our own smoothing filter, which the
    UI could add on top of Beam.
    """
    from webcamgaze.beam import frame_gaze

    hv, ok = frame_gaze(run.frames, geom, min_conf)
    out = score_gaze(run, geom, hv, hv, ok)
    filt = np.full_like(hv, np.nan)
    f = OneEuro2D(params)
    for i in np.flatnonzero(ok):
        filt[i] = f(hv[i, 0], hv[i, 1], run.frames[i]["t_ms"] / 1000.0)
    smoothed = score_gaze(run, geom, hv, filt, ok)
    out["with_one_euro"] = {
        "centre_median_deg": smoothed["w3"]["centre"]["median_deg"],
        "outer_median_deg": smoothed["w3"]["outer"]["median_deg"],
        "jitter_deg": smoothed["w4"]["median_rms_deg"],
    }
    out["w5"] = beam_timing(run)
    out["w5"]["dot_arrival_ms"] = dot_arrival(run, geom, hv, ok)
    conf = np.array([f.get("conf", 0) for f in run.frames])
    out["confidence"] = {name: int((conf == v).sum()) for name, v in (("lost", 0), ("low", 1), ("medium", 2), ("high", 3))}
    out["min_confidence"] = min_conf
    return out


def beam_timing(run: RunData) -> dict:
    """Beam's update rate and how evenly its samples arrive. W5 itself can't be measured."""
    t = np.array([f["t_ms"] for f in run.frames], dtype=np.float64)
    b = np.array([f["beam_s"] for f in run.frames], dtype=np.float64) * 1000.0
    note = "not measured: Beam does not say when the camera frame behind a sample was taken"
    if len(t) < 3:
        return {"pass": None, "note": note, "samples": len(t)}
    step = np.diff(b)
    step = step[step > 0]
    lag = t - b
    lag -= lag.min()  # delivery delay relative to the fastest sample, not absolute
    return {
        "pass": None,
        "note": note,
        "samples": len(t),
        "beam_hz": _r(1000.0 / np.median(step), 1) if len(step) else None,
        "beam_interval_ms": {"p50": _r(np.median(step)), "p95": _r(np.percentile(step, 95))} if len(step) else None,
        "delivery_spread_ms": {"p50": _r(np.median(lag)), "p95": _r(np.percentile(lag, 95))},
    }


def latency(run: RunData) -> dict:
    g = np.array([f["gaze_ms"] for f in run.frames if "gaze_ms" in f], dtype=np.float64)
    tr = np.array([f["track_ms"] for f in run.frames], dtype=np.float64)
    span = (run.frames[-1]["t_ms"] - run.frames[0]["t_ms"]) / 1000.0 if len(run.frames) > 1 else 0.0
    tracking = {
        "tracker_ms": {"p50": _r(np.percentile(tr, 50)), "p95": _r(np.percentile(tr, 95))} if len(tr) else None,
        "fps": _r(len(run.frames) / span, 1) if span > 0 else None,
    }
    if len(g) == 0:
        return {"pass": False, "note": "no live gaze samples in this run", **tracking}
    p95 = float(np.percentile(g, 95))
    return {
        "pass": bool(p95 <= W5_P95_MS),
        "capture_to_gaze_ms": {"p50": _r(np.percentile(g, 50)), "p95": _r(p95), "max": _r(g.max())},
        "limit_ms": W5_P95_MS,
        **tracking,
    }


def flash_latency(run: RunData) -> dict:
    """Delay from each screen switch to the first frame whose brightness crossed halfway."""
    t = np.array([f["t_ms"] for f in run.frames], dtype=np.float64)
    b = np.array([f.get("brightness", 0.0) for f in run.frames], dtype=np.float64)
    delays = []
    ev = run.meta["flash"]
    for k, e in enumerate(ev):
        t_sw = e["t_ms"]
        t_next = ev[k + 1]["t_ms"] if k + 1 < len(ev) else t_sw + 600
        before = b[(t < t_sw) & (t >= t_sw - 300)]
        after = b[(t >= t_sw + 300) & (t < t_next)]
        if len(before) < 2 or len(after) < 2:
            continue
        lo, hi = float(np.median(before)), float(np.median(after))
        if abs(hi - lo) < 2.0:  # the face barely changed brightness; can't time it
            continue
        mid = (lo + hi) / 2
        cand = np.flatnonzero((t >= t_sw) & (t < t_next) & ((b - mid) * np.sign(hi - lo) > 0))
        if len(cand):
            delays.append(t[cand[0]] - t_sw)
    if not delays:
        return {"measured": False, "note": "the screen switch did not change the camera image enough to time it"}
    d = np.array(delays)
    return {"measured": True, "switches": len(d), "screen_to_frame_ms": {"p50": _r(np.median(d)), "max": _r(d.max())}}


def adapted_w3(run: RunData, geom: ScreenGeometry, filt: np.ndarray, valid: np.ndarray, warm: int = 3) -> dict:
    """W3 as click correction would leave it, treating each dot as a click.

    Dots are taken in the order shown. Each is scored with the correction
    learned from the dots before it (adapt.ClickOffset), then teaches it with its
    own mean error. The first ``warm`` dots only teach, as the first clicks of a
    session would.
    """
    from webcamgaze.adapt import ClickOffset

    off = ClickOffset()
    lab = _window_labels(run)
    angles = target_angles(run, geom)
    pooled: dict[str, list] = {"centre": [], "outer": []}
    for k, tg in enumerate(run.targets):
        m = (lab == k) & valid
        if not m.any():
            continue
        if k >= warm:
            corr = filt[m] * off.gain + off.shift
            pooled[geom.region(tg["x"])].append(angular_errors(corr, np.repeat(angles[k][None, :], int(m.sum()), 0), geom.distance_cm))
        off.update(np.mean(filt[m], axis=0), angles[k])

    def med(lst):
        return _r(float(np.median(np.concatenate(lst)))) if lst else None

    c, o = med(pooled["centre"]), med(pooled["outer"])
    return {
        "pass": bool(c is not None and c <= W3_CENTRE_DEG and o is not None and o <= W3_OUTER_DEG),
        "all_median_deg": med(pooled["centre"] + pooled["outer"]),
        "centre_median_deg": c,
        "outer_median_deg": o,
        "dots_scored": sum(len(x) for x in pooled.values()),
        "warm_dots": warm,
        "offset_deg": [_r(float(x)) for x in off.offset],
        "gain": [_r(float(x), 3) for x in off.gain],
    }


def drift(before: dict, after: dict, minutes: float) -> dict:
    b, a = before["w3"]["all_median_deg"], after["w3"]["all_median_deg"]
    if b is None or a is None:
        return {"pass": False, "note": "a validation pass had no usable frames"}
    grow = a - b
    return {
        "pass": bool(grow <= W6_DRIFT_DEG),
        "minutes": round(minutes, 1),
        "before_deg": b,
        "after_deg": a,
        "growth_deg": round(grow, 2),
        "centre_after_deg": after["w3"]["centre"]["median_deg"],
        "outer_after_deg": after["w3"]["outer"]["median_deg"],
        "limit_deg": W6_DRIFT_DEG,
        **_adapted_drift(before, after),
    }


def _adapted_drift(before: dict, after: dict) -> dict:
    """W6 with click correction on: the growth in the corrected error between the checks."""
    b, a = (before.get("w3_adapted") or {}).get("all_median_deg"), (after.get("w3_adapted") or {}).get("all_median_deg")
    if b is None or a is None:
        return {}
    return {"adapted": {"pass": bool(a - b <= W6_DRIFT_DEG), "before_deg": b, "after_deg": a, "growth_deg": _r(a - b),
                        "centre_after_deg": after["w3_adapted"]["centre_median_deg"], "outer_after_deg": after["w3_adapted"]["outer_median_deg"]}}  # fmt: skip


POSE_VARS = ("yaw", "pitch", "roll", "tx", "ty", "tz", "ear")


def run_conditions(run: RunData) -> dict:
    """Median head pose, eye openness, frame brightness and eye width over a run's dot windows."""
    from webcamgaze.gazemodel import BASE_VARS, base_variables

    feats, face = run.features()
    lab = _window_labels(run)
    use = face & (lab >= 0)
    out: dict = {}
    if use.any():
        b = base_variables(feats[use])
        for n in POSE_VARS:
            out[n] = _r(float(np.median(b[:, BASE_VARS.index(n)])), 3)
    bright = [f.get("brightness") for f, u in zip(run.frames, use) if u and f.get("brightness") is not None]
    out["brightness"] = _r(float(np.median(bright)), 1) if bright else None
    out["eye_width_px"] = _r(eye_width_px(run), 1)
    return out


def offset_corrected(run: RunData, model: GazeModel, geom: ScreenGeometry, params: OneEuroParams | None = None, n: int = 3) -> float | None:
    """Median error on a check after removing the offset seen on its n dots nearest the centre.

    The other dots are scored, so this is what a short n-dot recentre before use
    would leave. None when the check has too few dots.
    """
    _, filt, valid = predict_run(run, model, params)
    lab = _window_labels(run)
    angles = target_angles(run, geom)
    err = {}
    for k in range(len(run.targets)):
        m = (lab == k) & valid
        if m.any():
            err[k] = np.nanmean(filt[m], axis=0) - angles[k]
    if len(err) <= n:
        return None
    near = sorted(err, key=lambda k: float(np.hypot(*angles[k])))[:n]
    off = np.mean([err[k] for k in near], axis=0)
    return _r(float(np.median([np.hypot(*(err[k] - off)) for k in err if k not in near])), 2)


def drift_report(cal: RunData, vals: list[RunData], geom: ScreenGeometry, params: OneEuroParams | None = None) -> dict:
    """For each camera: conditions in each run, and every candidate model's error on each check.

    Shows whether the head, the light or the model moved between the first check
    and a later one, and which model would have held.
    """
    from webcamgaze.gazemodel import CANDIDATES

    views = [("camera 1", cal, vals)]
    if cal.second is not None and all(v.second is not None for v in vals):
        views.append(("camera 2", cal.second, [v.second for v in vals]))
    out = {"cameras": []}
    for name, c, vs in views:
        cam = {"camera": name, "conditions": {"calibration": run_conditions(c), "checks": [run_conditions(v) for v in vs]}, "models": []}
        for cand in CANDIDATES:
            try:
                model, _ = fit_from_run(c, geom, only=(cand.name,))
            except (ValueError, AssertionError):  # too few dots, or no eye-mesh columns
                continue
            checks = []
            for v in vs:
                w3 = evaluate_run(v, model, geom, params)["w3"]
                checks.append({"all_deg": w3["all_median_deg"], "centre_deg": w3["centre"]["median_deg"], "outer_deg": w3["outer"]["median_deg"],
                               "bias_h_deg": w3["centre"]["bias_h_deg"], "bias_v_deg": w3["centre"]["bias_v_deg"],
                               "after_offset_deg": offset_corrected(v, model, geom, params)})  # fmt: skip
            cam["models"].append({"model": cand.name, "alpha": model.alpha, "cv_deg": model.info["cv_median_deg"], "checks": checks})
        out["cameras"].append(cam)
    return out


def evaluate_gazepointer_run(run: RunData, geom: ScreenGeometry, coords: str = "auto", params: OneEuroParams | None = None) -> dict:
    """Beam's scoring on GazePointer's gaze point, at the right pixel scale.

    GazePointer may report gaze in Windows' scaled pixels. "physical" and
    "logical" force one; "auto" uses what the mouse cursor showed while
    recording, and if it showed nothing, the scale whose dots score better
    (both are reported).
    """
    import copy

    from webcamgaze.beam import frame_gaze
    from webcamgaze.gazepointer import frames_at_scale

    pct = run.meta.get("windows_scale_percent") or 100
    rect = tuple(run.meta.get("beam_rect") or (0, 0, geom.width_px, geom.height_px))
    size = (geom.width_px, geom.height_px)
    scored = {}
    for name, sc in (("physical", 1.0), ("logical", pct / 100.0)):
        if name in scored or (coords != "auto" and coords != name):
            continue
        r = copy.copy(run)
        r.frames = frames_at_scale(run.frames, rect, size, sc)
        scored[name] = evaluate_beam_run(r, geom, 3, params)
        scored[name]["scale"] = sc
        hv, ok = frame_gaze(r.frames, geom, 3)
        scored[name]["w3_adapted"] = adapted_w3(r, geom, hv, ok)
        if pct == 100:
            break
    if coords != "auto" or len(scored) == 1:
        chosen = next(iter(scored))
        how = "given" if coords != "auto" else "Windows scaling is 100%"
    else:
        cs = run.meta.get("gp_cursor_scale")
        if cs is not None:
            chosen = "physical" if cs == 1.0 else "logical"
            how = "from the mouse cursor"
        else:
            chosen = min(scored, key=lambda k: scored[k]["w3"]["all_median_deg"] if scored[k]["w3"]["all_median_deg"] is not None else 1e9)
            how = "from the dots (the cursor did not follow the gaze)"
    out = scored[chosen]
    out["coords"] = {"used": chosen, "scale": out.pop("scale"), "how": how,
                     "other": {k: v["w3"]["all_median_deg"] for k, v in scored.items() if k != chosen}}  # fmt: skip
    for v in scored.values():
        v.pop("scale", None)
    return out
