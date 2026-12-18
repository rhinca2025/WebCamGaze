"""End-to-end checks with the real model on a moving test face (no camera needed)."""

import json

import numpy as np
import pytest

from conftest import FakeCamera, moving_face_frames


def test_tracker_finds_face_and_iris(model, portrait):
    from webcamgaze.tracker import FaceTracker

    frames = moving_face_frames(portrait, n=5)
    with FaceTracker() as t:
        res = [t.process(f, i * 33) for i, f in enumerate(frames)]
    assert all(r.landmarks is not None and r.landmarks.shape == (478, 3) for r in res)
    assert res[0].matrix is not None and res[0].matrix.shape == (4, 4)


def test_tracker_rejects_non_increasing_time(model, portrait):
    from webcamgaze.tracker import FaceTracker

    f = moving_face_frames(portrait, n=1)[0]
    with FaceTracker() as t:
        t.process(f, 10)
        with pytest.raises(ValueError):
            t.process(f, 10)


def test_tracker_is_deterministic(model, portrait):
    from webcamgaze.tracker import FaceTracker

    frames = moving_face_frames(portrait, n=40)

    def run():
        with FaceTracker() as t:
            return b"".join(t.process(f, i * 33).raw_record() for i, f in enumerate(frames))

    assert run() == run()


def test_bench_live_with_fake_camera(model, portrait):
    from webcamgaze.bench import bench_live
    from webcamgaze.camera import CameraConfig

    cam = FakeCamera(moving_face_frames(portrait, n=60), fps=30, mode="latest")
    r = bench_live(CameraConfig(), seconds=3, warmup=1, camera=cam)
    assert r["face_ratio"] > 0.9
    assert r["camera_fps"] > 25
    assert r["tracker_ms"]["p50"] > 0
    assert set(r["checks"]) == {"cpu", "camera", "pipeline", "face_in_view"}


@pytest.mark.parametrize("codec", ["jpg", "png"])
def test_record_then_verify(model, portrait, tmp_path, codec):
    from webcamgaze.camera import CameraConfig
    from webcamgaze.session import new_session_dir, record, verify

    cam = FakeCamera(moving_face_frames(portrait, n=60), fps=30, mode="queue")
    d = new_session_dir(tmp_path)
    meta = record(CameraConfig(width=640, height=480), d, seconds=3, warmup=0.5, codec=codec, camera=cam)
    assert meta["frames"] >= 60
    assert meta["frames_with_face"] >= 0.9 * meta["frames"]

    r = verify(d, runs=2)
    c = r["checks"]
    assert c["long_enough"] is False  # 3 s, not 10 min
    assert c["frames_identical"] and c["matches_live"] and c["replays_agree"]
    assert c["adapter_identical"] and c["digests_match_meta"]
    assert all(run["max_landmark_diff"] == 0.0 for run in r["runs"])


def test_verify_detects_tampering(model, portrait, tmp_path):
    from webcamgaze.camera import CameraConfig
    from webcamgaze.session import new_session_dir, record, verify

    cam = FakeCamera(moving_face_frames(portrait, n=30), fps=30, mode="queue")
    d = new_session_dir(tmp_path)
    record(CameraConfig(width=640, height=480), d, seconds=1.5, warmup=0.2, camera=cam)
    lines = (d / "packets.jsonl").read_text().splitlines()
    # Tamper with a packet the 30 Hz adapter poll actually returns. A slow runner
    # can deliver two frames inside one poll tick, and a packet no tick sees
    # cannot change the adapter trace.
    from webcamgaze.packet import GazePacket
    from webcamgaze.sources import ReplayPacketSource, VirtualClock

    packets = [GazePacket.from_dict(json.loads(line)) for line in lines]
    clock = VirtualClock(0)
    src = ReplayPacketSource(packets, clock)
    seen = set()
    while clock() <= src.end_ms:
        q = src.receive()
        if q is not None:
            seen.add(q.idx)
        clock.advance(1000.0 / 30)
    k = next(i for i, q in enumerate(packets) if i >= 5 and q.idx in seen)
    p = json.loads(lines[k])
    p["conf"] = 0.5
    lines[k] = json.dumps(p, sort_keys=True, separators=(",", ":"))
    (d / "packets.jsonl").write_text("\n".join(lines) + "\n")
    r = verify(d, runs=1)
    assert not r["checks"]["matches_live"]
    assert not r["checks"]["adapter_identical"]
    assert r["runs"][0]["packets_identical"] == r["frames"] - 1


def test_record_refuses_when_disk_is_short(model, tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple

    from webcamgaze.camera import CameraConfig
    from webcamgaze.session import record

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(1, 1, 10_000))
    with pytest.raises(RuntimeError, match="GB needed"):
        record(CameraConfig(), tmp_path, seconds=600, camera=FakeCamera([np.zeros((4, 4, 3), np.uint8)]))
