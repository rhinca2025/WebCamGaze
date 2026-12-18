"""Per-user calibration model: webcam features to gaze angles.

Inputs are the per-frame vectors from features.gaze_features (iris position in
each eye, eyelid position, eye openness, head pose and head position). Outputs
are gaze angles (h, v) in degrees as defined in screen.py; ScreenGeometry turns
them into pixels.

Several small candidate models are fitted with ridge regression and the one with
the lowest leave-one-target-out error is kept. Leaving out whole targets, not
frames, matters: frames of one target are nearly identical, so leaving out
single frames would let an overfitted model look perfect.

One candidate, "eyemesh", is a plain ridge on the EyeTrax-style eye-mesh block
(features.eye_mesh), as EyeTrax does it (StandardScaler + Ridge); it competes in
the same cross-validation as the others.

Only NumPy is used, so nothing here adds a dependency or a license.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from webcamgaze.features import GAZE_FEATURES, MESH_DIM

# 2: features gained the eye-mesh block, so version 1 files cannot be read.
FORMAT_VERSION = 2
STORED_FEATURES = [*GAZE_FEATURES, f"eyemesh:{MESH_DIM}"]
_I = {n: i for i, n in enumerate(GAZE_FEATURES)}

# Derived variables. The two eyes' u axes point in opposite directions (each runs
# inner to outer corner), so their difference is horizontal gaze and their sum is
# vergence; v and the lid position share a direction, so they are averaged.
BASE_VARS = (
    "eh", "ev", "elid", "ear",
    "u_r", "v_r", "lid_r", "u_l", "v_l", "lid_l",
    "yaw", "pitch", "roll", "tx", "ty", "tz",
)  # fmt: skip


def base_variables(x: np.ndarray) -> np.ndarray:
    """BASE_VARS, followed by the eye-mesh columns when x has them."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    c = lambda n: x[:, _I[n]]  # noqa: E731
    cols = {
        "eh": (c("u_l") - c("u_r")) / 2,
        "ev": (c("v_l") + c("v_r")) / 2,
        "elid": (c("lid_l") + c("lid_r")) / 2,
        "ear": (c("ear_l") + c("ear_r")) / 2,
    }
    for n in ("u_r", "v_r", "lid_r", "u_l", "v_l", "lid_l", "yaw", "pitch", "roll", "tx", "ty", "tz"):
        cols[n] = c(n)
    named = np.column_stack([cols[n] for n in BASE_VARS])
    return np.hstack([named, x[:, len(GAZE_FEATURES):]])


@dataclass(frozen=True)
class Candidate:
    name: str
    quad: tuple[str, ...]  # variables expanded to all products up to degree 2
    lin: tuple[str, ...]  # variables added linearly
    mesh: bool = False  # use the eye-mesh block, linearly, instead


CANDIDATES = (
    Candidate("lin", (), ("eh", "ev", "elid", "yaw", "pitch", "roll")),
    Candidate("quad", ("eh", "ev", "elid"), ("yaw", "pitch", "roll")),
    Candidate("quad-joint", ("eh", "ev", "elid", "yaw", "pitch"), ("roll",)),
    Candidate("per-eye", (), ("u_r", "v_r", "lid_r", "u_l", "v_l", "lid_l", "yaw", "pitch", "roll")),
    Candidate("eyemesh", (), (), mesh=True),
)
# Models that also use where the head sits (tx, ty, tz). They win the
# cross-validation when the user holds still, but the head never sits in the
# same place twice: in both first real runs they went from about 2-4 deg to
# 23-38 deg after a 15-minute break. Kept only so older calibration files load.
RETIRED_CANDIDATES = (
    Candidate("quad+pos", ("eh", "ev", "elid"), ("yaw", "pitch", "roll", "tx", "ty", "tz")),
    Candidate("quad+per-eye+pos", ("eh", "ev", "elid"), ("u_r", "u_l", "yaw", "pitch", "roll", "tx", "ty", "tz")),
)
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
# Live gaze holds its last estimate when the eyes are this much less open than
# during calibration. 0.6 let half blinks through, which threw single dots off
# by 10 to 20 degrees in the first real runs; 0.8 removes them.
LIVE_BLINK_RATIO = 0.8
_BI = {n: i for i, n in enumerate(BASE_VARS)}


def design(z: np.ndarray, cand: Candidate) -> np.ndarray:
    """Design matrix (no intercept column) from standardized base variables z."""
    if cand.mesh:
        return z[:, len(BASE_VARS):]
    cols = []
    q = [z[:, _BI[n]] for n in cand.quad]
    cols.extend(q)
    for a, b in itertools.combinations_with_replacement(range(len(q)), 2):
        cols.append(q[a] * q[b])
    cols.extend(z[:, _BI[n]] for n in cand.lin)
    return np.column_stack(cols)


def ridge(a: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ridge with an unpenalized intercept. Returns (column means, coef, intercept)."""
    am = a.mean(axis=0)
    ym = y.mean(axis=0)
    ac = a - am
    n, k = ac.shape
    lhs = ac.T @ ac + alpha * n * np.eye(k)
    coef = np.linalg.solve(lhs, ac.T @ (y - ym))
    return am, coef, ym


def angular_errors(pred: np.ndarray, true: np.ndarray, distance_cm: float = 60.0) -> np.ndarray:
    """Per-row visual angle in degrees between predicted and true (h, v)."""

    def rays(hv: np.ndarray) -> np.ndarray:
        h = np.radians(np.clip(hv[:, 0], -89, 89))
        v = np.radians(np.clip(hv[:, 1], -89, 89))
        dx = distance_cm * np.tan(h)
        dy = np.tan(v) * np.hypot(distance_cm, dx)
        return np.column_stack([dx, dy, np.full_like(dx, distance_cm)])

    a, b = rays(np.atleast_2d(pred)), rays(np.atleast_2d(true))
    cross = np.linalg.norm(np.cross(a, b), axis=1)
    dot = np.einsum("ij,ij->i", a, b)
    return np.degrees(np.arctan2(cross, dot))


@dataclass
class GazeModel:
    candidate: str
    alpha: float
    base_mean: np.ndarray
    base_std: np.ndarray
    design_mean: np.ndarray
    coef: np.ndarray  # (k, 2)
    intercept: np.ndarray  # (2,)
    ear_ref: float  # typical eye openness during calibration, for blink rejection
    info: dict = field(default_factory=dict)

    def _cand(self) -> Candidate:
        return next(c for c in CANDIDATES + RETIRED_CANDIDATES if c.name == self.candidate)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Feature rows (n, FEATURE_DIM) to (n, 2) gaze angles in degrees."""
        z = (base_variables(x) - self.base_mean) / self.base_std
        a = design(z, self._cand())
        return (a - self.design_mean) @ self.coef + self.intercept

    def predict_one(self, x: np.ndarray) -> tuple[float, float]:
        h, v = self.predict(x[None, :])[0]
        return float(h), float(v)

    def is_blink(self, x: np.ndarray, ratio: float = LIVE_BLINK_RATIO) -> bool:
        """True for a blink or a half-closed eye, whose iris points are unreliable."""
        ear = (x[_I["ear_l"]] + x[_I["ear_r"]]) / 2
        return bool(ear < ratio * self.ear_ref)

    def to_dict(self) -> dict:
        return {
            "format": FORMAT_VERSION,
            "features": STORED_FEATURES,
            "candidate": self.candidate,
            "alpha": self.alpha,
            "base_mean": self.base_mean.tolist(),
            "base_std": self.base_std.tolist(),
            "design_mean": self.design_mean.tolist(),
            "coef": self.coef.tolist(),
            "intercept": self.intercept.tolist(),
            "ear_ref": self.ear_ref,
            "info": self.info,
        }

    @staticmethod
    def from_dict(d: dict) -> "GazeModel":
        if d.get("format") != FORMAT_VERSION or d.get("features") != STORED_FEATURES:
            raise ValueError("calibration was made by a different version; please calibrate again")
        return GazeModel(
            candidate=d["candidate"],
            alpha=float(d["alpha"]),
            base_mean=np.asarray(d["base_mean"], dtype=np.float64),
            base_std=np.asarray(d["base_std"], dtype=np.float64),
            design_mean=np.asarray(d["design_mean"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=np.asarray(d["intercept"], dtype=np.float64),
            ear_ref=float(d["ear_ref"]),
            info=d.get("info", {}),
        )


def clean_samples(x: np.ndarray, groups: np.ndarray, blink_ratio: float = 0.6, mad_k: float = 4.0) -> np.ndarray:
    """Boolean mask of usable calibration frames.

    Drops blinks (eye openness well below the session median) and, per target,
    frames whose eye features sit far from that target's median: glances away,
    a late saccade, a tracking glitch.
    """
    b = base_variables(x)
    ear = b[:, _BI["ear"]]
    keep = np.isfinite(b).all(axis=1)
    if keep.any():
        keep &= ear >= blink_ratio * np.median(ear[keep])
    eye = b[:, [_BI["eh"], _BI["ev"], _BI["elid"]]]
    floor = np.maximum(np.median(np.abs(eye[keep] - np.median(eye[keep], axis=0)), axis=0), 1e-4) if keep.any() else 1e-4
    for g in np.unique(groups):
        m = (groups == g) & keep
        if m.sum() < 5:
            continue
        med = np.median(eye[m], axis=0)
        mad = np.maximum(np.median(np.abs(eye[m] - med), axis=0), 0.25 * floor)
        bad = (np.abs(eye - med) > mad_k * 1.4826 * mad).any(axis=1)
        keep &= ~((groups == g) & bad)
    return keep


def _standardize(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = b.mean(axis=0)
    std = b.std(axis=0)
    std[std < 1e-9] = 1.0
    return mean, std


def _fit(b: np.ndarray, y: np.ndarray, cand: Candidate, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean, std = _standardize(b)
    a = design((b - mean) / std, cand)
    am, coef, ym = ridge(a, y, alpha)
    return mean, std, am, coef, ym


def _predict(b, mean, std, cand, am, coef, ym) -> np.ndarray:
    a = design((b - mean) / std, cand)
    return (a - am) @ coef + ym


def cross_validate_alphas(b: np.ndarray, y: np.ndarray, groups: np.ndarray, cand: Candidate, alphas, distance_cm: float,
                          score: np.ndarray | None = None) -> list[float]:  # fmt: skip
    """Median leave-one-target-out angular error in degrees, for each ridge strength in ``alphas``.

    ``score`` (bool per frame) limits the median to those held-out frames, so
    frames of a gliding dot help the fit without their looser labels counting
    in the error; every frame is scored when it is None.

    The design matrix is built once, standardized over all frames, and each fold's
    ridge system comes from the full sums minus the held-out target's, so a fold
    costs one small solve instead of a pass over every frame. The final model
    (``_fit``) is still standardized on its own training frames.
    """
    mean, std = _standardize(b)
    a = design((b - mean) / std, cand)
    k = a.shape[1]
    labels = np.unique(groups)
    gram, col_sum, cross, y_sum, count = a.T @ a, a.sum(axis=0), a.T @ y, y.sum(axis=0), len(a)
    parts = {}
    for g in labels:
        m = groups == g
        ag, yg = a[m], y[m]
        parts[g] = (m, ag.T @ ag, ag.sum(axis=0), ag.T @ yg, yg.sum(axis=0), int(m.sum()))
    errs: list[list[np.ndarray]] = [[] for _ in alphas]
    eye = np.eye(k)
    for g in labels:
        m, g_gram, g_sum, g_cross, g_ysum, n_g = parts[g]
        n_t = count - n_g
        if n_t < 10:
            continue
        am = (col_sum - g_sum) / n_t
        ym = (y_sum - g_ysum) / n_t
        centred = (gram - g_gram) - n_t * np.outer(am, am)
        rhs = (cross - g_cross) - n_t * np.outer(am, ym)
        if score is not None:
            m = m & score
            if not m.any():
                continue
        test = a[m] - am
        for j, alpha in enumerate(alphas):
            coef = np.linalg.solve(centred + alpha * n_t * eye, rhs)
            errs[j].append(angular_errors(test @ coef + ym, y[m], distance_cm))
    return [float(np.median(np.concatenate(e))) if e else math.inf for e in errs]


def cross_validate(b: np.ndarray, y: np.ndarray, groups: np.ndarray, cand: Candidate, alpha: float, distance_cm: float) -> float:
    """Median leave-one-target-out angular error in degrees."""
    return cross_validate_alphas(b, y, groups, cand, (alpha,), distance_cm)[0]


def fit_model(x: np.ndarray, y: np.ndarray, groups: np.ndarray, distance_cm: float = 60.0, only: tuple[str, ...] | None = None,
              score: np.ndarray | None = None) -> GazeModel:  # fmt: skip
    """Fit every candidate, keep the one with the lowest cross-validated error.

    x: (n, FEATURE_DIM) features of clean frames; y: (n, 2) target angles in
    degrees; groups: (n,) target index of each frame (frames of one group are held
    out together); score: which frames the cross-validated error is measured on. Rows of only
    len(GAZE_FEATURES) columns are accepted too; then the eye-mesh model is skipped.
    """
    if len(np.unique(groups)) < 6:
        raise ValueError("need frames from at least 6 targets to calibrate")
    b = base_variables(x)
    scores = {}
    best = None
    has_mesh = b.shape[1] > len(BASE_VARS)
    for cand in CANDIDATES:
        if (cand.mesh and not has_mesh) or (only is not None and cand.name not in only):
            continue
        for alpha, e in zip(ALPHAS, cross_validate_alphas(b, y, groups, cand, ALPHAS, distance_cm, score)):
            scores[f"{cand.name}@{alpha:g}"] = round(e, 3)
            if best is None or e < best[0]:
                best = (e, cand, alpha)
    assert best is not None
    cv_err, cand, alpha = best
    mean, std, am, coef, ym = _fit(b, y, cand, alpha)
    ear = b[:, _BI["ear"]]
    fit_err = angular_errors(_predict(b, mean, std, cand, am, coef, ym), y, distance_cm)
    if score is not None and score.any():
        fit_err = fit_err[score]
    return GazeModel(
        candidate=cand.name,
        alpha=alpha,
        base_mean=mean,
        base_std=std,
        design_mean=am,
        coef=coef,
        intercept=ym,
        ear_ref=float(np.median(ear)),
        info={
            "cv_median_deg": round(cv_err, 3),
            "fit_median_deg": round(float(np.median(fit_err)), 3),
            "frames": int(len(y)),
            "targets": int(len(np.unique(groups))),
            "cv_scores": scores,
        },
    )
