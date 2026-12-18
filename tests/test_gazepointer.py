"""GazePointer as a gaze source, against a stand-in GazePointer on a local port.

The stand-in speaks the documented feed: the client sends b"xml" and its AppKey
as a .NET length-prefixed string, the server answers "ok", then sends one
length-prefixed XML document per sample.
"""

import socket
import threading
import time

import numpy as np
import pytest

from webcamgaze import gazepointer as gp
from webcamgaze.cli import compact_gazepointer, main
from webcamgaze.evaluate import evaluate_gazepointer_run
from webcamgaze.run import RunData, Timing
from webcamgaze.screen import ScreenGeometry
from webcamgaze.targets import NullDisplay

FAST = Timing(settle_s=0.15, sample_s=0.2, start_delay_s=0.05)


class TargetDisplay(NullDisplay):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.current = None
        self.marks = []

    def target(self, x, y, progress, sampling):
        self.current = (x, y)
        self.marks.append(self.rec_mark)


def sample_xml(gx, gy, head=(0.1, -0.2, 60.0, 1.0, 2.0, 3.0)):
    names = gp.FIELDS
    vals = (gx, gy, *head)
    body = "".join(f"<{n}>{v}</{n}>" for n, v in zip(names, vals))
    return f'<?xml version="1.0" encoding="utf-16"?><CGazeData xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">{body}</CGazeData>'


class FakeGazePointer(threading.Thread):
    """Serves gaze that follows the dot on the display, divided by ``report_scale``."""

    def __init__(self, display, report_scale=1.0, offset_px=(0.0, 0.0), noise_px=4.0, hz=60.0, reply="ok", junk_every=0):
        super().__init__(daemon=True)
        self.display, self.report_scale, self.offset, self.noise, self.hz, self.reply, self.junk_every = display, report_scale, offset_px, noise_px, hz, reply, junk_every
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.got = b""
        self.halt = threading.Event()
        self.rng = np.random.default_rng(3)

    def run(self):
        conn, _ = self.srv.accept()
        with conn:
            conn.settimeout(2)
            while len(self.got) < 3 + 1 + len(gp.DEMO_KEY):
                self.got += conn.recv(64)
            conn.sendall(gp.encode_string(self.reply))
            if not self.reply.startswith("ok"):
                return
            n = 0
            while not self.halt.is_set():
                n += 1
                tx, ty = self.display.current or (1720.0, 720.0)
                x = (tx + self.offset[0] + self.rng.normal(0, self.noise)) / self.report_scale
                y = (ty + self.offset[1] + self.rng.normal(0, self.noise)) / self.report_scale
                msg = "not a sample" if self.junk_every and n % self.junk_every == 0 else sample_xml(x, y)
                try:
                    conn.sendall(gp.encode_string(msg))
                except OSError:
                    return
                time.sleep(1.0 / self.hz)

    def stop(self):
        self.halt.set()
        self.srv.close()


def _client(server):
    c = gp.GazeFlowClient(port=server.port, timeout_s=2)
    c.connect()
    return c


def test_strings_round_trip_with_long_lengths():
    for n in (0, 5, 127, 128, 300, 70000):
        a, b = socket.socketpair()
        s = "x" * n
        a.sendall(gp.encode_string(s))
        assert gp.Stream(b).read_string() == s
        a.close()
        b.close()
    assert gp.encode_len(300) == bytes([0xAC, 0x02])


def test_parse_sample_reads_the_eight_numbers():
    s = gp.parse_sample(sample_xml(1234.5, 678.25))
    assert s["GazeX"] == 1234.5 and s["GazeY"] == 678.25 and s["HeadZ"] == 60.0
    assert gp.parse_sample("<CGazeData><GazeX>1</GazeX></CGazeData>") is None
    assert gp.parse_sample("closing") is None
    assert gp.parse_sample(sample_xml("1,5", 2))["GazeX"] == 1.5  # decimal comma from some Windows locales


def test_handshake_sends_xml_and_the_key():
    srv = FakeGazePointer(TargetDisplay())
    srv.start()
    c = _client(srv)
    try:
        assert c.reply == "ok"
        assert srv.got.startswith(b"xml" + bytes([len(gp.DEMO_KEY)]) + gp.DEMO_KEY.encode())
        assert c.read()["GazeX"] > 0
    finally:
        c.close()
        srv.stop()


def test_refused_key_and_no_app_say_what_to_do():
    srv = FakeGazePointer(TargetDisplay(), reply="AppKey not valid")
    srv.start()
    with pytest.raises(RuntimeError, match="refused"):
        _client(srv)
    srv.stop()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(RuntimeError, match="Start GazePointer"):
        gp.GazeFlowClient(port=port, timeout_s=1).connect()


def _run(monkeypatch, scale_pct=100, report_scale=1.0, coords="auto", **kw):
    import webcamgaze.phase1 as p1

    monkeypatch.setattr(p1, "windows_scale_percent", lambda: scale_pct)
    monkeypatch.setattr(gp, "cursor_pos", lambda: None)  # a CI runner's cursor sits still
    geom = ScreenGeometry()
    display = TargetDisplay()
    srv = FakeGazePointer(display, report_scale, **kw)
    srv.start()
    c = _client(srv)
    try:
        run, res = p1.gazepointer_validate(display, c, geom, FAST, coords, start_timeout_s=10)
    finally:
        c.close()
        srv.stop()
    return geom, display, run, res


def test_validate_scores_gazepointer_like_beam(monkeypatch):
    geom, display, run, res = _run(monkeypatch, junk_every=7)
    assert res["w3"]["pass"] and res["w3"]["centre"]["median_deg"] < 0.5
    assert res["w4"]["pass"] and 40 < res["w5"]["beam_hz"] < 70
    assert len(res["points"]) == 21 and res["coords"]["used"] == "physical"
    assert set(display.marks) == {"REC GazePointer"} and display.rec_mark is None
    assert res["w3_adapted"]["all_median_deg"] is not None
    again = RunData.load(run.folder)
    assert again.meta["source"] == "gazepointer" and len(again.landmarks) == 0
    assert "rx" in again.frames[0] and len(again.frames[0]["head"]) == 6
    assert evaluate_gazepointer_run(again, geom)["w3"]["all_median_deg"] == res["w3"]["all_median_deg"]


def test_scaled_pixels_are_found_from_the_dots(monkeypatch):
    # GazePointer not DPI aware at 150%: it reports 2293 x 960 for a 3440 x 1440 screen.
    geom, _, run, res = _run(monkeypatch, scale_pct=150, report_scale=1.5)
    assert res["coords"]["used"] == "logical" and res["coords"]["scale"] == 1.5
    assert res["w3"]["pass"] and res["coords"]["other"]["physical"] > 5
    forced = evaluate_gazepointer_run(run, geom, "physical")
    assert not forced["w3"]["pass"] and forced["coords"]["how"] == "given"


def test_cursor_tells_the_scale():
    pairs = [(x, y, x * 1.5 + 3, y * 1.5 - 2) for x, y in zip(np.linspace(100, 2000, 40), np.linspace(100, 900, 40))]
    assert gp.guess_scale(pairs, 1.5) == 1.5
    assert gp.guess_scale([(x, y, x, y) for x, y, _, _ in pairs], 1.5) == 1.0
    rng = np.random.default_rng(0)
    assert gp.guess_scale([(x, y, rng.uniform(0, 3440), rng.uniform(0, 1440)) for x, y, _, _ in pairs], 1.5) is None
    assert gp.guess_scale([], 1.0) == 1.0


def test_check_and_score_cli(monkeypatch, tmp_path, capsys):
    import webcamgaze.phase1 as p1

    monkeypatch.setattr(p1, "windows_scale_percent", lambda: 100)
    display = TargetDisplay()
    srv = FakeGazePointer(display)
    srv.start()
    c = _client(srv)
    try:
        r = p1.gazepointer_check(c, ScreenGeometry(), seconds=0.5)
    finally:
        c.close()
        srv.stop()
    assert r["samples"] > 10 and r["reply"] == "ok" and len(r["last_raw_gaze"]) == 2
    geom, _, run, res = _run(monkeypatch)
    _, _, run2, _ = _run(monkeypatch, offset_px=(0.0, 2 * 38.4))
    assert main(["gazepointer-score", str(run.folder), str(run2.folder), "--out", str(tmp_path / "s.json")]) == 0
    out = capsys.readouterr().out
    assert "GazePointer sends" in out and "W6" in out
    summary = {"system": {"webcamgaze": "x", "os": "y", "python": "z"}, "setup": "s", "validation": res, "w6": {"pass": False, "note": "skipped"}}
    text = compact_gazepointer(summary)
    assert "W3 PASS" in text and "Pixels: physical" in text
