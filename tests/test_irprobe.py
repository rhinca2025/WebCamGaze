"""The IR probe, with a stand-in for Windows' frame-source API (pywinrt 4)."""

import asyncio
import datetime
import enum
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from webcamgaze import irprobe as ip
from webcamgaze.cli import build_parser, main
from webcamgaze.features import NUM_LANDMARKS

W, H = 340, 340


def eye_image(lit=True, pupil=True, glint=True):
    img = np.full((H, W), 90 if lit else 30, np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for cx in (120, 220):
        d = np.hypot(xx - cx, yy - 150)
        img[d <= 8] = 70 if lit else 25  # iris, 16 px across
        if pupil:
            img[d <= 3] = 15
        if glint and lit:
            img[(np.abs(xx - cx - 2) <= 0) & (np.abs(yy - 148) <= 0)] = 250
    return img


def landmarks():
    lm = np.zeros((NUM_LANDMARKS, 3), np.float32)

    def put(i, x, y):
        lm[i, :2] = (x / W, y / H)

    for cx, e in ((120, ip.EYES["r"]), (220, ip.EYES["l"])):
        put(e["outer"], cx - 20 if e is ip.EYES["r"] else cx + 20, 150)
        put(e["inner"], cx + 20 if e is ip.EYES["r"] else cx - 20, 150)
        put(e["iris"], cx, 150)
        put(e["ring"][0], cx - 8, 150)
        put(e["ring"][1], cx + 8, 150)
    return lm


def test_analyse_measures_sizes_pupil_and_glint():
    frames = [eye_image(lit=i % 2 == 0) for i in range(10)]
    cap = ip.IrCapture(frames, [i / 30 for i in range(10)], [i % 2 == 0 for i in range(10)], ip.IrFormat(W, H, 30, "L8"))
    s, crops = ip.analyse(cap, lambda img, t: landmarks())
    assert s["frames"] == 10 and s["fps"] == 30.0 and s["size"] == "340x340"
    assert s["ir_light_on_share"] == 0.5
    assert s["brightness_light_on_off"][0] > s["brightness_light_on_off"][1]
    assert s["face_found_share"] == 1.0
    assert s["eye_px_median"] == pytest.approx(40, abs=0.1)
    assert s["iris_px_median"] == pytest.approx(16, abs=0.1)
    assert s["pupil_contrast_light_on_median"] > 0.5  # dark pupil
    assert s["glint_light_on_median"] > 0.5
    assert 0 < len(crops) <= 6 and crops[0].shape == (160, 320)
    text = ip.summary_text(s, None)
    assert "iris across 16.0 px" in text and "send this back" in text


def test_analyse_without_pupil_or_face():
    cap = ip.IrCapture([eye_image(pupil=False, glint=False)] * 4, [0, 0.033, 0.066, 0.1], [None] * 4, None)
    s, _ = ip.analyse(cap, lambda img, t: landmarks())
    assert abs(s["pupil_contrast_median"]) < 0.05 and s["ir_light_on_share"] is None
    s, crops = ip.analyse(cap, lambda img, t: None)
    assert s["face_found_share"] == 0.0 and s["eye_px_median"] is None and crops == []
    s, _ = ip.analyse(ip.IrCapture([], [], [], None), lambda img, t: None)
    assert s["frames"] == 0 and "no frames arrived" in s["notes"]


# ------------------------------------------------------------------ fake WinRT


class PF(enum.IntEnum):
    GRAY16 = 57
    GRAY8 = 62
    BGRA8 = 87
    NV12 = 103


class Kind(enum.IntEnum):
    COLOR = 1
    INFRARED = 2


class Status(enum.IntEnum):
    SUCCESS = 0
    UNKNOWN_FAILURE = 1


class Share(enum.IntEnum):
    EXCLUSIVE_CONTROL = 0
    SHARED_READ_ONLY = 1


class Done:
    def __init__(self, value=None):
        self.value = value

    def __await__(self):
        if False:
            yield
        return self.value


class BitmapBuffer(bytearray):
    """Supports the buffer protocol on every Python, like pywinrt's IMemoryBufferReference."""

    def __init__(self, data, stride, start=0):
        super().__init__(data)
        self.stride, self.start = stride, start

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def get_plane_description(self, i):
        return NS(start_index=self.start, stride=self.stride)


class Bitmap:
    """Pixels padded to a 4-byte stride, as Windows does."""

    def __init__(self, arr, fmt):
        self.arr, self.bitmap_pixel_format = arr, fmt
        self.pixel_height, self.pixel_width = arr.shape[:2]

    def lock_buffer(self, mode):
        a = np.ascontiguousarray(self.arr)
        row = a.reshape(a.shape[0], -1).view(np.uint8)
        stride = (row.shape[1] + 3) // 4 * 4 + 4
        pad = np.zeros((a.shape[0], stride), np.uint8)
        pad[:, : row.shape[1]] = row
        return BitmapBuffer(b"\0" * 8 + pad.tobytes(), stride, start=8)


class Imaging:
    BitmapPixelFormat = PF
    BitmapBufferAccessMode = NS(READ=0)

    class SoftwareBitmap:
        @staticmethod
        def convert(bm, target):
            if target != PF.GRAY8 or bm.bitmap_pixel_format not in (PF.NV12, PF.GRAY16):
                raise OSError("unsupported conversion")
            a = bm.arr if bm.arr.dtype == np.uint8 else (bm.arr >> 8).astype(np.uint8)
            return Bitmap(a[: bm.pixel_height].copy(), PF.GRAY8)


def test_bitmap_to_gray_handles_stride_and_formats():
    img = eye_image()[:, :337]  # odd width forces row padding
    assert np.array_equal(ip.bitmap_to_gray(Bitmap(img, PF.GRAY8), Imaging), img)
    assert np.array_equal(ip.bitmap_to_gray(Bitmap(img, PF.NV12), Imaging), img)
    g16 = (img.astype(np.uint16) * 4)  # 10-bit sensor values in 16 bits; GRAY8 conversion refused below
    out = ip.bitmap_to_gray(Bitmap(g16, PF.GRAY16), NS(**{**Imaging.__dict__, "SoftwareBitmap": NS(convert=lambda b, t: (_ for _ in ()).throw(OSError("no")))}))
    assert out.max() == 255 and np.corrcoef(out.ravel(), img.ravel())[0, 1] > 0.99
    bgra = np.dstack([img, img, img, np.full_like(img, 255)])
    out = ip.bitmap_to_gray(Bitmap(bgra, PF.BGRA8), Imaging)
    assert np.abs(out.astype(int) - img).max() <= 1


class FakeWinRT:
    def __init__(self, n_frames=12, exclusive_ok=True, ir=True):
        self.n, self.exclusive_ok, self.has_ir = n_frames, exclusive_ok, ir
        self.formats = [self._format(340, 340, 30), self._format(640, 360, 15)]
        self.set_to = None
        fake = self

        class MediaCapture:
            def __init__(self):
                self.frame_sources = {}
                self.closed = False

            def initialize_async(self, settings):
                if settings.sharing_mode == Share.EXCLUSIVE_CONTROL and not fake.exclusive_ok:
                    raise OSError("in use")
                self.frame_sources = {"ir#0": fake.source()}
                return Done()

            def create_frame_reader_async(self, source):
                return Done(fake.reader())

            def close(self):
                self.closed = True

        self.capture = NS(
            MediaCapture=MediaCapture,
            MediaCaptureInitializationSettings=lambda: NS(),
            MediaCaptureSharingMode=Share,
            MediaCaptureMemoryPreference=NS(CPU=1),
            StreamingCaptureMode=NS(VIDEO=2),
        )
        groups = [NS(display_name="Logitech BRIO", source_infos=[NS(id="rgb#0", source_kind=Kind.COLOR)] + ([NS(id="ir#0", source_kind=Kind.INFRARED)] if ir else []))]
        self.frames = NS(
            MediaFrameSourceGroup=NS(find_all_async=lambda: Done(groups)),
            MediaFrameSourceKind=Kind,
            MediaFrameReaderAcquisitionMode=NS(REALTIME=0),
            MediaFrameReaderStartStatus=Status,
        )

    @staticmethod
    def _format(w, h, fps):
        return NS(video_format=NS(width=w, height=h), frame_rate=NS(numerator=fps, denominator=1), subtype="L8")

    def source(self):
        fake = self

        def set_format_async(f):
            fake.set_to = f
            return Done()

        return NS(supported_formats=self.formats, current_format=self.formats[0], set_format_async=set_format_async)

    def reader(self):
        fake = self
        state = {"i": 0, "repeat": False}

        def acquire():
            i = state["i"]
            if i >= fake.n:
                return None
            state["repeat"] = not state["repeat"]
            if not state["repeat"]:
                state["i"] += 1  # every frame is offered twice; the probe must skip the repeat
            lit = i % 2 == 0
            bm = Bitmap(eye_image(lit=lit), PF.GRAY8)
            vmf = NS(software_bitmap=bm, infrared_media_frame=NS(is_illuminated=lit))
            return NS(system_relative_time=datetime.timedelta(seconds=10 + i / 30), video_media_frame=vmf, close=lambda: None)

        return NS(acquisition_mode=None, start_async=lambda: Done(Status.SUCCESS), stop_async=lambda: Done(), try_acquire_latest_frame=acquire, close=lambda: None)

    def tuple(self):
        return (self.capture, self.frames, Imaging)


def test_capture_picks_largest_format_and_skips_repeats():
    fake = FakeWinRT()
    src, cap = asyncio.run(ip.probe(0, 0.5, None, fake.tuple()))
    assert src.group == "Logitech BRIO" and [f.label() for f in src.formats] == ["340x340 30 fps L8", "640x360 15 fps L8"]
    assert fake.set_to is fake.formats[1] and cap.fmt.width == 640
    assert len(cap.frames) == 12 and cap.t_s[0] == 0 and cap.t_s[-1] == pytest.approx(11 / 30)
    assert cap.lit[:3] == [True, False, True]


def test_capture_shared_when_exclusive_refused_and_requested_format():
    fake = FakeWinRT(exclusive_ok=False)
    _, cap = asyncio.run(ip.probe(0, 0.3, "640x360", fake.tuple()))
    assert fake.set_to is None and cap.fmt.width == 340 and any("shared" in n for n in cap.notes)
    fake = FakeWinRT()
    asyncio.run(ip.probe(0, 0.3, "340x340", fake.tuple()))
    assert fake.set_to is fake.formats[0]


def test_no_ir_camera_is_reported():
    with pytest.raises(RuntimeError, match="no infrared camera"):
        asyncio.run(ip.probe(0, 0.1, None, FakeWinRT(ir=False).tuple()))
    with pytest.raises(RuntimeError, match="no IR source 3"):
        asyncio.run(ip.probe(3, 0.1, None, FakeWinRT().tuple()))


def test_run_probe_saves_images_and_summary(tmp_path):
    fake = FakeWinRT()
    s, folder = ip.run_probe(0, 0.3, None, 4, tmp_path / "p", fake.tuple(), detect=lambda img, t: landmarks())
    files = sorted(p.name for p in folder.iterdir())
    assert "eyes.png" in files and "summary.json" in files
    assert sum(f.startswith("frame-") for f in files) == 4 and "frame-00-light-on.png" in files
    saved = json.loads((folder / "summary.json").read_text())
    assert saved["camera"] == "Logitech BRIO" and saved["iris_px_median"] == pytest.approx(16, abs=0.1)
    assert ip.list_sources_dicts(fake.tuple())[0]["formats"] == ["340x340 30 fps L8", "640x360 15 fps L8"]


def test_cli_without_winrt_prints_install_hint(capsys, monkeypatch):
    monkeypatch.setattr(ip, "load_winrt", lambda: (_ for _ in ()).throw(RuntimeError(ip.INSTALL_HINT)))
    assert main(["ir-probe", "--list"]) == 1
    assert '.[ir]' in capsys.readouterr().err
    a = build_parser().parse_args(["ir-probe", "--seconds", "3", "--format", "640x360", "--keep", "0"])
    assert (a.seconds, a.format, a.keep, a.source) == (3.0, "640x360", 0, 0)
