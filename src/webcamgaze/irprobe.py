"""Probe the infrared (Windows Hello) camera: can it see the pupil at the desk?

The Logitech BRIO has a second, infrared sensor with its own IR lights for
Windows Hello. OpenCV cannot open it; Windows exposes it only through its
frame-source API (Windows.Media.Capture.Frames), reached here through the
pywinrt packages (MIT), installed with the optional "ir" extra.

`wcg ir-probe` records a few seconds from that sensor, finds the face with the
same MediaPipe Face Landmarker as the colour path, and measures what matters for
an IR pupil tracker: how many pixels the eye and iris cover, how often the IR
lights are on, and whether the pupil stands out (dark pupil) or a corneal
reflection of the IR light (glint) is visible. It also writes enlarged eye
close-ups so the person can look for themselves.

This is a measurement only; nothing here estimates gaze.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

INSTALL_HINT = (
    "The IR probe needs Windows and the pywinrt packages (MIT). In the WebCamGaze folder run:\n"
    '  .venv\\Scripts\\python -m pip install -e ".[ir]"'
)

# MediaPipe face-mesh points used here: eye corners and the iris rings.
EYES = {
    "r": {"outer": 33, "inner": 133, "iris": 468, "ring": (469, 471)},
    "l": {"outer": 263, "inner": 362, "iris": 473, "ring": (474, 476)},
}


@dataclass
class IrFormat:
    width: int
    height: int
    fps: float
    subtype: str

    def label(self) -> str:
        return f"{self.width}x{self.height} {self.fps:g} fps {self.subtype}"


@dataclass
class IrSource:
    index: int
    group: str
    source_id: str
    formats: list[IrFormat] = field(default_factory=list)


@dataclass
class IrCapture:
    frames: list[np.ndarray]  # uint8 (h, w)
    t_s: list[float]  # seconds from the first frame
    lit: list[bool | None]  # whether Windows says the IR light was on
    fmt: IrFormat | None
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- Windows side


def load_winrt():
    """Import the WinRT projections lazily; a missing package becomes the install hint."""
    try:
        from winrt.windows.graphics import imaging
        from winrt.windows.media import capture
        from winrt.windows.media.capture import frames
    except ImportError as e:  # also covers non-Windows systems
        raise RuntimeError(INSTALL_HINT) from e
    return capture, frames, imaging


def _fmt(f) -> IrFormat:
    vf = f.video_format
    r = f.frame_rate
    fps = r.numerator / r.denominator if r and r.denominator else 0.0
    return IrFormat(int(vf.width), int(vf.height), round(fps, 2), str(f.subtype))


async def find_sources(w=None) -> list[IrSource]:
    """Every infrared frame source, with its formats when they can be read."""
    capture, frames, _ = w or load_winrt()
    out = []
    for group in await frames.MediaFrameSourceGroup.find_all_async():
        for info in group.source_infos:
            if info.source_kind != frames.MediaFrameSourceKind.INFRARED:
                continue
            out.append(IrSource(len(out), str(group.display_name), str(info.id)))
            out[-1]._group = group  # type: ignore[attr-defined]
    return out


async def _open(w, src: IrSource):
    capture, frames, _ = w
    last = None
    for mode in (capture.MediaCaptureSharingMode.EXCLUSIVE_CONTROL, capture.MediaCaptureSharingMode.SHARED_READ_ONLY):
        settings = capture.MediaCaptureInitializationSettings()
        settings.source_group = src._group  # type: ignore[attr-defined]
        settings.sharing_mode = mode
        settings.memory_preference = capture.MediaCaptureMemoryPreference.CPU
        settings.streaming_capture_mode = capture.StreamingCaptureMode.VIDEO
        mc = capture.MediaCapture()
        try:
            await mc.initialize_async(settings)
            return mc, mode == capture.MediaCaptureSharingMode.EXCLUSIVE_CONTROL
        except Exception as e:  # pywinrt raises OSError with the HRESULT
            last = e
            mc.close()
    raise RuntimeError(f"Windows would not open the IR camera ({last}). Close apps using the camera and try again.")


def bitmap_to_gray(bm, imaging) -> np.ndarray:
    """A SoftwareBitmap (Gray8, Gray16, NV12, BGRA8, ...) to a uint8 (h, w) array."""
    pf = imaging.BitmapPixelFormat
    plans = ((pf.GRAY8, 1, np.uint8), (pf.GRAY16, 2, np.uint16), (pf.BGRA8, 4, np.uint8))
    last = None
    for target, bpp, dtype in plans:
        try:
            b = bm if bm.bitmap_pixel_format == target else imaging.SoftwareBitmap.convert(bm, target)
        except Exception as e:
            last = e
            continue
        w, h = int(b.pixel_width), int(b.pixel_height)
        with b.lock_buffer(imaging.BitmapBufferAccessMode.READ) as bb:
            plane = bb.get_plane_description(0)
            with memoryview(bb) as mv:
                raw = np.frombuffer(mv, dtype=np.uint8).copy()
        rows = raw[plane.start_index : plane.start_index + plane.stride * h].reshape(h, plane.stride)
        px = rows[:, : w * bpp]
        if bpp == 1:
            return px.copy()
        if bpp == 2:
            v = px.copy().view(np.uint16).reshape(h, w)
            top = max(int(v.max()), 1)
            return (v.astype(np.float32) * (255.0 / top)).astype(np.uint8)
        bgra = px.reshape(h, w, 4)
        return (0.114 * bgra[..., 0] + 0.587 * bgra[..., 1] + 0.299 * bgra[..., 2]).astype(np.uint8)
    raise RuntimeError(f"could not read the IR frame's pixels ({last})")


async def capture_ir(src: IrSource, seconds: float, want: str | None = None, w=None) -> IrCapture:
    """Record `seconds` of frames from one IR source, as fast as they arrive."""
    w = w or load_winrt()
    capture, frames, imaging = w
    notes: list[str] = []
    mc, exclusive = await _open(w, src)
    try:
        fs = mc.frame_sources[src.source_id]
        formats = list(fs.supported_formats)
        src.formats = [_fmt(f) for f in formats]
        fmt = _fmt(fs.current_format) if fs.current_format else None
        if exclusive and formats:
            pick = _pick_format(src.formats, want)
            if pick is not None:
                await fs.set_format_async(formats[pick])
                fmt = src.formats[pick]
        elif not exclusive:
            notes.append("opened shared, so the format could not be chosen")
        reader = await mc.create_frame_reader_async(fs)
        reader.acquisition_mode = frames.MediaFrameReaderAcquisitionMode.REALTIME
        status = await reader.start_async()
        if status != frames.MediaFrameReaderStartStatus.SUCCESS:
            raise RuntimeError(f"the IR frame reader did not start ({status.name})")
        out = IrCapture([], [], [], fmt, notes)
        seen = None
        t0 = None
        end = time.perf_counter() + seconds
        try:
            while time.perf_counter() < end:
                ref = reader.try_acquire_latest_frame()
                if ref is None or ref.system_relative_time is None or ref.system_relative_time == seen:
                    if ref is not None:
                        ref.close()  # the same frame again; release it so Windows can reuse the buffer
                    await asyncio.sleep(0.002)
                    continue
                seen = ref.system_relative_time
                t = seen.total_seconds()
                t0 = t if t0 is None else t0
                try:
                    vmf = ref.video_media_frame
                    bm = vmf.software_bitmap if vmf is not None else None
                    if bm is None:
                        continue
                    lit = None
                    try:
                        ir = vmf.infrared_media_frame
                        lit = bool(ir.is_illuminated) if ir is not None else None
                    except Exception:
                        pass
                    out.frames.append(bitmap_to_gray(bm, imaging))
                    out.t_s.append(t - t0)
                    out.lit.append(lit)
                finally:
                    ref.close()
        finally:
            await reader.stop_async()
            reader.close()
        return out
    finally:
        mc.close()


def _pick_format(formats: list[IrFormat], want: str | None) -> int | None:
    """Index of the requested 'WxH' format, else the most pixels, then the highest rate."""
    if not formats:
        return None
    if want:
        ww, hh = (int(v) for v in want.lower().split("x"))
        for i, f in enumerate(formats):
            if (f.width, f.height) == (ww, hh):
                return i
    return max(range(len(formats)), key=lambda i: (formats[i].width * formats[i].height, formats[i].fps))


# ---------------------------------------------------------------- analysis


def _disc_stats(img: np.ndarray, cx: float, cy: float, r_in: float, r_out: float) -> np.ndarray:
    h, w = img.shape
    x0, x1 = max(int(cx - r_out - 1), 0), min(int(cx + r_out + 2), w)
    y0, y1 = max(int(cy - r_out - 1), 0), min(int(cy + r_out + 2), h)
    if x1 <= x0 or y1 <= y0:
        return np.empty(0)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - cx, yy - cy)
    return img[y0:y1, x0:x1][(d >= r_in) & (d <= r_out)].astype(np.float64)


def eye_measures(img: np.ndarray, lm_px: np.ndarray, eye: dict) -> dict:
    """Sizes in pixels and pupil/glint contrast for one eye in one frame."""
    width = float(np.linalg.norm(lm_px[eye["outer"]] - lm_px[eye["inner"]]))
    a, b = eye["ring"]
    iris_d = float(np.linalg.norm(lm_px[a] - lm_px[b]))
    cx, cy = lm_px[eye["iris"]]
    r = iris_d / 2
    out = {"eye_px": width, "iris_px": iris_d}
    if r < 1.5:
        return out
    centre = _disc_stats(img, cx, cy, 0.0, max(0.35 * r, 0.75))
    iris = _disc_stats(img, cx, cy, 0.55 * r, 0.9 * r)
    whole = _disc_stats(img, cx, cy, 0.0, r)
    if centre.size and iris.size:
        im = float(np.median(iris))
        out["pupil_contrast"] = (im - float(np.median(centre))) / max(im, 1.0)
        out["glint"] = (float(whole.max()) - im) / 255.0
    return out


def eye_crop(img: np.ndarray, lm_px: np.ndarray, eye: dict, size: int = 160) -> np.ndarray:
    """Square close-up around one eye, enlarged with visible pixels."""
    import cv2

    c = (lm_px[eye["outer"]] + lm_px[eye["inner"]]) / 2
    half = max(float(np.linalg.norm(lm_px[eye["outer"]] - lm_px[eye["inner"]])), 4.0)
    h, w = img.shape
    x0, y0 = int(round(c[0] - half)), int(round(c[1] - half))
    n = int(round(2 * half))
    pad = np.zeros((n, n), np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + n, w), min(y0 + n, h)
    if sx1 > sx0 and sy1 > sy0:
        pad[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_NEAREST)


def _med(v: list[float]) -> float | None:
    v = [x for x in v if x is not None and math.isfinite(x)]
    return round(float(np.median(v)), 3) if v else None


def analyse(cap: IrCapture, detect: Callable[[np.ndarray, int], np.ndarray | None], sheet_frames: int = 6) -> tuple[dict, list[np.ndarray]]:
    """Summary numbers and eye close-ups.

    detect(gray, t_ms) returns (478, 2+) normalized landmarks or None.
    """
    n = len(cap.frames)
    s: dict = {"frames": n, "format": cap.fmt.label() if cap.fmt else None, "notes": list(cap.notes)}
    if n == 0:
        s["notes"].append("no frames arrived")
        return s, []
    h, w = cap.frames[0].shape
    s["size"] = f"{w}x{h}"
    if n > 1 and cap.t_s[-1] > 0:
        s["fps"] = round((n - 1) / cap.t_s[-1], 1)
    bright = np.array([float(f.mean()) for f in cap.frames])
    s["brightness_p10_p90"] = [round(float(np.percentile(bright, 10)), 1), round(float(np.percentile(bright, 90)), 1)]
    known = [x for x in cap.lit if x is not None]
    s["ir_light_on_share"] = round(sum(known) / len(known), 2) if known else None
    if known and 0 < sum(known) < len(known):
        lit = np.array([x is True for x in cap.lit])
        s["brightness_light_on_off"] = [round(float(bright[lit].mean()), 1), round(float(bright[~lit & np.array([x is not None for x in cap.lit])].mean()), 1)]

    per = {k: [] for k in ("eye_px", "iris_px", "pupil_contrast", "glint")}
    per_lit = {k: [] for k in ("pupil_contrast", "glint")}
    faces = 0
    picks: list[tuple[bool | None, np.ndarray, np.ndarray]] = []
    for i, img in enumerate(cap.frames):
        lm = detect(img, int(round(cap.t_s[i] * 1000)) + i)
        if lm is None:
            continue
        faces += 1
        px = np.asarray(lm, dtype=np.float64)[:, :2] * np.array([w, h])
        for eye in EYES.values():
            m = eye_measures(img, px, eye)
            for k, v in m.items():
                per[k].append(v)
                if k in per_lit and cap.lit[i]:
                    per_lit[k].append(v)
        picks.append((cap.lit[i], img, px))
    s["face_found_share"] = round(faces / n, 2)
    for k, v in per.items():
        s[f"{k}_median"] = _med(v)
    for k, v in per_lit.items():
        s[f"{k}_light_on_median"] = _med(v)
    crops = []
    if picks:
        lit_first = [p for p in picks if p[0]] + [p for p in picks if not p[0]]
        step = max(len(lit_first) // sheet_frames, 1)
        for lit_flag, img, px in lit_first[::step][:sheet_frames]:
            crops.append(np.hstack([eye_crop(img, px, EYES["r"]), eye_crop(img, px, EYES["l"])]))
    return s, crops


def contact_sheet(crops: list[np.ndarray]) -> np.ndarray | None:
    if not crops:
        return None
    gap = np.full((4, crops[0].shape[1]), 255, np.uint8)
    rows = []
    for c in crops:
        rows += [c, gap]
    return np.vstack(rows[:-1])


def save(folder: Path, cap: IrCapture, summary: dict, crops: list[np.ndarray], keep: int) -> Path:
    import cv2

    folder.mkdir(parents=True, exist_ok=True)
    idx = np.linspace(0, len(cap.frames) - 1, num=min(keep, len(cap.frames))).round().astype(int) if keep > 0 and cap.frames else []
    for k, i in enumerate(idx):
        lit = {True: "on", False: "off", None: "unknown"}[cap.lit[i]]
        cv2.imwrite(str(folder / f"frame-{k:02d}-light-{lit}.png"), cap.frames[i])
    sheet = contact_sheet(crops)
    if sheet is not None:
        cv2.imwrite(str(folder / "eyes.png"), sheet)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return folder


def mediapipe_detector():
    """detect(gray, t_ms) using the colour path's Face Landmarker."""
    import cv2

    from webcamgaze.tracker import FaceTracker

    tracker = FaceTracker()

    def detect(gray: np.ndarray, t_ms: int):
        r = tracker.process(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), t_ms)
        return r.landmarks

    detect.close = tracker.close  # type: ignore[attr-defined]
    return detect


def summary_text(s: dict, folder: Path | None) -> str:
    def f(v, unit=""):
        return "n/a" if v is None else f"{v}{unit}"

    lines = [
        "================ IR probe summary (send this back) ================",
        f"IR camera: {s.get('camera', 'n/a')} | format {f(s.get('format'))} | frames {s['frames']} | {f(s.get('fps'), ' fps')} measured",
        f"IR light on in {f(s.get('ir_light_on_share'))} of frames | brightness on/off {f(s.get('brightness_light_on_off'))} | p10/p90 {f(s.get('brightness_p10_p90'))}",
        f"Face found in {f(s.get('face_found_share'))} of frames",
        f"Eye width {f(s.get('eye_px_median'), ' px')} | iris across {f(s.get('iris_px_median'), ' px')}",
        f"Pupil contrast {f(s.get('pupil_contrast_light_on_median'))} with IR light on (above 0 = darker than the iris) | glint {f(s.get('glint_light_on_median'))} (0 to 1)",
    ]
    for n in s.get("notes", []):
        lines.append(f"Note: {n}")
    lines.append("=" * 67)
    if folder is not None:
        lines.append(f"Eye close-ups and a few frames (images of your face, kept on this PC): {folder}")
    return "\n".join(lines)


async def probe(index: int, seconds: float, want: str | None, w=None) -> tuple[IrSource, IrCapture]:
    sources = await find_sources(w)
    if not sources:
        raise RuntimeError("Windows lists no infrared camera. Is the BRIO plugged in and Windows Hello's camera enabled?")
    if not 0 <= index < len(sources):
        raise RuntimeError(f"no IR source {index}; there are {len(sources)} (see --list)")
    src = sources[index]
    return src, await capture_ir(src, seconds, want, w)


def list_sources_dicts(w=None) -> list[dict]:
    w = w or load_winrt()

    async def go():
        out = []
        for s in await find_sources(w):
            d = {"index": s.index, "camera": s.group}
            try:
                mc, _ = await _open(w, s)
                try:
                    d["formats"] = [_fmt(f).label() for f in mc.frame_sources[s.source_id].supported_formats]
                finally:
                    mc.close()
            except RuntimeError as e:
                d["formats"] = f"not readable: {e}"
            out.append(d)
        return out

    return asyncio.run(go())


def run_probe(index: int, seconds: float, want: str | None, keep: int, folder: Path, w=None, detect=None) -> tuple[dict, Path]:
    src, cap = asyncio.run(probe(index, seconds, want, w))
    det = detect or mediapipe_detector()
    try:
        summary, crops = analyse(cap, det)
    finally:
        if hasattr(det, "close"):
            det.close()
    summary["camera"] = src.group
    summary["formats_offered"] = [f.label() for f in src.formats]
    return summary, save(folder, cap, summary, crops, keep)


