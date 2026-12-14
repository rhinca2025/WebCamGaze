import json

import numpy as np

from webcamgaze.packet import GazePacket, StreamDigest, canonical_json, make_packet
from webcamgaze.sources import ReplayPacketSource, VirtualClock, adapter_trace_digest


def test_no_face_packet():
    p = make_packet(3, 100, None, None, 640, 480)
    assert p.conf == 0.0 and p.x is None and p.head is None
    assert json.loads(p.encode())["idx"] == 3


def test_canonical_encoding_is_stable_and_round_trips():
    rng = np.random.default_rng(0)
    lm = rng.random((478, 3)).astype(np.float32)
    m = np.eye(4, dtype=np.float32)
    a = make_packet(1, 33, lm, m, 1280, 720)
    b = make_packet(1, 33, lm.copy(), m.copy(), 1280, 720)
    assert a.encode() == b.encode()
    assert GazePacket.from_dict(json.loads(a.encode())).encode() == a.encode()
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_stream_digest_depends_on_order():
    d1, d2 = StreamDigest(), StreamDigest()
    for s in ("a", "b"):
        d1.add(s)
    for s in ("b", "a"):
        d2.add(s)
    assert d1.hexdigest() != d2.hexdigest() and d1.count == 2


def test_replay_source_returns_newest_without_blocking():
    pk = [GazePacket(idx=i, t=t) for i, t in enumerate((0, 33, 66, 100))]
    clock = VirtualClock(-1)
    src = ReplayPacketSource(pk, clock)
    assert src.receive() is None
    clock.now_ms = 50
    assert src.receive().idx == 1
    clock.now_ms = 1000
    assert src.receive().idx == 3


def test_adapter_trace_is_deterministic_and_sensitive():
    pk = [GazePacket(idx=i, t=i * 33, conf=1.0) for i in range(300)]
    a, ticks = adapter_trace_digest(pk)
    b, _ = adapter_trace_digest(list(pk))
    assert a == b and ticks > 250
    pk[150] = GazePacket(idx=150, t=150 * 33, conf=0.0)
    assert adapter_trace_digest(pk)[0] != a
