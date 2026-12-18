"""Synthetic face landmarks whose eyes look at known screen points.

A crude but geometric eye: the iris slides along the eye axis with horizontal
eye-in-head angle and moves down (with the upper lid) for downward gaze; the
head takes part of each gaze shift, as people do on a wide screen. Good enough
to test that features, fitting, filtering and scoring fit together, not to
estimate real accuracy.
"""

from __future__ import annotations

import math

import numpy as np

from webcamgaze import features as F
from webcamgaze.run import RunData
from webcamgaze.tracker import RAW_FLOATS

W, H = 1280, 720


def _eye(lm, idx, lids, iris_ring, cx, cy, width, gx, gy, sign):
    outer, inner, u1, u2, l2, l1 = idx
    half = width / 2
    lm[outer] = (cx + sign * half, cy, 0)
    lm[inner] = (cx - sign * half, cy, 0)
    open_ = 0.30 * width * (1 - 0.35 * gy)  # lids close a little when looking down
    top = cy - open_ / 2 + 0.10 * width * gy
    bot = cy + open_ / 2 + 0.02 * width * gy
    for k, f in ((u1, 0.25), (u2, -0.25)):
        lm[k] = (cx + sign * f * width, top, 0)
    for k, f in ((l1, 0.25), (l2, -0.25)):
        lm[k] = (cx + sign * f * width, bot, 0)
    lm[lids[0]] = (cx, top, 0)
    lm[lids[1]] = (cx, bot, 0)
    ix = cx + 0.22 * width * gx
    iy = cy + 0.12 * width * gy
    for j in range(5):
        lm[iris_ring + j] = (ix + (0 if j == 0 else 2 * math.cos(j)), iy + (0 if j == 0 else 2 * math.sin(j)), 0)


def face_record(h_deg: float, v_deg: float, rng: np.random.Generator, noise_px: float = 0.3, head_share: float = 0.4,
                head_noise_deg: float = 0.8, head_offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    # The head pose itself is noisy, so the model has to read the eyes.
    yaw = head_share * h_deg + rng.normal(0, head_noise_deg) + head_offset[0]
    pitch = head_share * v_deg + rng.normal(0, head_noise_deg) + head_offset[1]
    gx = math.sin(math.radians(h_deg - yaw)) * 2.2  # eye-in-head, scaled to iris travel
    gy = math.sin(math.radians(v_deg - pitch)) * 2.2
    lm = np.zeros((F.NUM_LANDMARKS, 3))
    cx = 640 + 6 * yaw
    cy = 330 + 4 * pitch
    _eye(lm, F.EYE_R, F.LID_R, F.IRIS_R, cx - 60, cy, 60, gx, gy, -1)
    _eye(lm, F.EYE_L, F.LID_L, F.IRIS_L, cx + 60, cy, 60, gx, gy, +1)
    lm[:, :2] += rng.normal(0, noise_px, (F.NUM_LANDMARKS, 2))
    lm[:, 0] /= W
    lm[:, 1] /= H
    m = F.rotation_from_euler_deg(yaw, -pitch, 0.0)
    m[:3, 3] = (0.5 * yaw + rng.normal(0, 0.3), 0.3 * pitch + rng.normal(0, 0.3), -55.0 + rng.normal(0, 0.5))
    rec = np.zeros(RAW_FLOATS, np.float32)
    rec[0] = 1
    rec[1 : 1 + F.NUM_LANDMARKS * 3] = lm.reshape(-1)
    rec[1 + F.NUM_LANDMARKS * 3 :] = m.reshape(-1)
    return rec


def synth_run(kind, targets, geom, fps=30.0, settle_s=1.0, sample_s=1.0, noise_px=0.3, blink_every=0, bias_deg=(0.0, 0.0), seed=0, gaze_ms=30.0,
              head_noise_deg=0.8, head_offsets=None):
    """head_offsets: per target (yaw, pitch) in degrees added to the head pose, e.g. a head-move round."""
    rng = np.random.default_rng(seed)
    frames, raws, tlist = [], [], []
    t = 0.0
    dt = 1000.0 / fps
    idx = 0
    for n_t, tg in enumerate(targets):
        h, v = geom.to_deg(tg.x, tg.y)
        off = head_offsets[n_t] if head_offsets is not None else (0.0, 0.0)
        share = rng.uniform(0.2, 0.6)  # how much of this shift the head takes
        t_on = t
        t_sample = t_on + settle_s * 1000
        t_off = t_sample + sample_s * 1000
        tlist.append({"i": tg.i, "x": tg.x, "y": tg.y, "t_on_ms": t_on, "t_sample_ms": t_sample, "t_off_ms": t_off})
        while t < t_off:
            # eyes reach the target 250 ms after it appears
            frac = min(1.0, (t - t_on) / 250.0)
            ph, pv = (tlist[-2]["_hv"] if len(tlist) > 1 else (h, v))
            hh = ph + (h - ph) * frac + bias_deg[0]
            vv = pv + (v - pv) * frac + bias_deg[1]
            rec = face_record(hh, vv, rng, noise_px, head_share=share, head_noise_deg=head_noise_deg, head_offset=off)
            if blink_every and idx % blink_every == 0:
                lmv = rec[1 : 1 + F.NUM_LANDMARKS * 3].reshape(F.NUM_LANDMARKS, 3)
                for k in (159, 386, 160, 158, 385, 387):
                    lmv[k, 1] = lmv[145 if k in (159, 160, 158) else 374, 1] - 0.0005
            raws.append(rec)
            frames.append({"idx": idx, "seq": idx, "t_ms": t, "face": True, "track_ms": 20.0, "gaze_ms": gaze_ms, "brightness": 100.0})
            idx += 1
            t += dt
        tlist[-1]["_hv"] = (h, v)
    for d in tlist:
        d.pop("_hv")
    meta = {"kind": kind, "frame_size": [W, H], "screen": geom.to_dict()}
    return RunData(kind, meta, tlist, frames, np.array(raws, np.float32))
