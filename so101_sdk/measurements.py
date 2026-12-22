"""Optional JSON Lines trace of the follower calls already made by the SDK."""

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from typing import TextIO

from .motions import Pose

logger = logging.getLogger(__name__)


class Measurements:
    """One recorder per physical session. No polling or motor commands."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.clock = monotonic
        self.enabled = True
        self.active = False

    def disable(self, reason: str) -> None:
        self.enabled = False
        self.active = False
        logger.exception("Disabling SO-101 measurements. %s", reason)

    def _emit(self, event: str, **fields: object) -> None:
        if not self.enabled:
            return
        try:
            self.stream.write(json.dumps({"event": event, **fields}, allow_nan=False) + "\n")
            if event == "end":
                self.stream.flush()
        except (OSError, ValueError, TypeError):
            self.disable("Measurement output failed")

    def begin(self, name: str, planned_s: float | None) -> None:
        if not self.enabled:
            return
        self.active = True
        self.name = name
        self.planned_s = planned_s
        self.started = self.clock()
        self.first_write: float | None = None
        self.last_write: float | None = None
        self.goal: Mapping[str, float] = {}
        self.peak: dict[str, float] = {}
        self.counts = {"read": 0, "write": 0}
        self.total_ms = {"read": 0.0, "write": 0.0}
        self.max_gap = 0.0
        self._emit("start", name=name, planned_s=planned_s)

    def _io(self, kind: str, started: float, finished: float, angles: Mapping[str, float]) -> None:
        ms = (finished - started) * 1000
        self.counts[kind] += 1
        self.total_ms[kind] += ms
        self._emit(kind, t_s=finished - self.started, io_ms=ms, joints_deg=angles)

    def feedback(self, started: float, finished: float, measured: Pose) -> None:
        if not self.active:
            return
        angles = vars(measured)
        # The read at the start of a poll belongs to the preceding command.
        for key, target in self.goal.items():
            self.peak[key] = max(self.peak.get(key, 0.0), abs(angles[key] - target))
        self._io("read", started, finished, angles)

    def command(self, started: float, finished: float, sent: Pose) -> None:
        if not self.active:
            return
        if self.last_write is None:
            self.first_write = finished
        else:
            self.max_gap = max(self.max_gap, finished - self.last_write)
        self.last_write = finished
        self.goal = vars(sent)
        self._io("write", started, finished, self.goal)

    def keyframe(self, index: int, planned_s: float, wait_s: float, measured: Pose, goal: Pose) -> None:
        if not self.active:
            return
        self._emit("keyframe", index=index, t_s=self.clock() - self.started, planned_s=planned_s,
                   wait_s=wait_s, target_deg=vars(goal), measured_deg=vars(measured))

    def end(self, status: str, error: Exception | None = None) -> None:
        if not self.active:
            return
        self.active = False
        span = (self.last_write or 0.0) - (self.first_write or 0.0)
        means = {k: self.total_ms[k] / n if n else None for k, n in self.counts.items()}
        self._emit("end", name=self.name, status=status, error=str(error) if error else None,
                   planned_s=self.planned_s, actual_s=self.clock() - self.started,
                   commands=self.counts["write"], reads=self.counts["read"],
                   command_hz=(self.counts["write"] - 1) / span if span > 0 else None,
                   max_command_gap_ms=1000 * self.max_gap, mean_io_ms=means,
                   peak_error_deg=self.peak or None)


@contextmanager
def record(path: Path | None) -> Iterator[Measurements | None]:
    """Open the output before connecting. A logging failure must never skip parking."""
    if path is None:
        yield None
        return
    stream = path.open("a", encoding="utf-8")
    recorder = Measurements(stream)
    try:
        yield recorder
    finally:
        try:
            stream.close()
        except OSError:
            logger.exception("Could not close SO-101 measurement file")
