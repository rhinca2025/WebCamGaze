"""Packet sources behind one interface, so the UI never knows where gaze comes from.

The plan's adapter (Phase 2) polls receive() on a 30 Hz timer and takes the
newest packet without blocking. Phase 0 needs the same thing for replay: a
recorded session played back against a clock gives exactly what a live run
would have handed the UI. A virtual clock makes that replay deterministic.
"""

from __future__ import annotations

import bisect
import hashlib
from typing import Callable, Iterable, Protocol

from webcamgaze.packet import GazePacket


class PacketSource(Protocol):
    def receive(self) -> GazePacket | None:
        """Newest packet available now, or None. Never blocks."""


class VirtualClock:
    def __init__(self, start_ms: int = 0) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance(self, ms: float) -> None:
        self.now_ms += ms


class ReplayPacketSource:
    """Plays recorded packets back against a clock (milliseconds since session start)."""

    def __init__(self, packets: Iterable[GazePacket], clock: Callable[[], float]) -> None:
        self._packets = sorted(packets, key=lambda p: p.t)
        self._times = [p.t for p in self._packets]
        self._clock = clock

    @property
    def end_ms(self) -> int:
        return self._times[-1] if self._times else 0

    def receive(self) -> GazePacket | None:
        i = bisect.bisect_right(self._times, self._clock()) - 1
        return self._packets[i] if i >= 0 else None


def adapter_trace_digest(packets: list[GazePacket], poll_hz: float = 30.0) -> tuple[str, int]:
    """Poll a replay source at poll_hz on a virtual clock and hash what each tick saw.

    Returns (sha256, number of ticks). Equal digests mean the UI would have seen
    the same packet on every tick.
    """
    clock = VirtualClock(0)
    src = ReplayPacketSource(packets, clock)
    h = hashlib.sha256()
    step = 1000.0 / poll_hz
    ticks = 0
    while clock() <= src.end_ms:
        p = src.receive()
        h.update(f"{ticks}:{-1 if p is None else p.idx}\n".encode())
        if p is not None:
            h.update(p.encode().encode())
        clock.advance(step)
        ticks += 1
    return h.hexdigest(), ticks
