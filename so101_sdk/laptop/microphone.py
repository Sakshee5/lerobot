from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Lock
from time import monotonic

import numpy as np

from .driver import _driver


class Microphone:
    def __init__(self, device: int | str | None = None, sample_rate: int = 48000) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self._sample = None
        self._open = False
        self._lock = Lock()
        self._blocks = deque(maxlen=25)
        self._sequence = 0

    @contextmanager
    def open(self) -> Iterator["Microphone"]:
        if self._open:
            raise RuntimeError("Microphone already open")
        first = Event()

        def receive(data: np.ndarray, frames: int, timing: object, status: object) -> None:
            try:
                if status:
                    raise RuntimeError(str(status))
                stamp, block = monotonic(), data[:, 0].copy()
                block.setflags(write=False)
                with self._lock:
                    self._sequence += 1
                    self._blocks.append((self._sequence, block))
                    self._sample = stamp, block
            except Exception as exc:
                self._sample = exc
            first.set()

        self._open = True
        try:
            with _driver().InputStream(device=self.device, samplerate=self.sample_rate,
                                       channels=1, dtype="float32", blocksize=self.sample_rate // 50,
                                       callback=receive):
                if not first.wait(3):
                    raise RuntimeError("No microphone samples")
                self.latest_block()
                yield self
        finally:
            self._open = False
            with self._lock:
                self._sample = None
                self._blocks.clear()

    def read_since(self, cursor: int | None) -> tuple[int, tuple[np.ndarray, ...]]:
        """Return an independent cursor and all retained blocks after it. None starts at the live edge."""
        if cursor is not None and (type(cursor) is not int or cursor < 0):
            raise ValueError("Invalid audio cursor")
        with self._lock:
            self.latest_block()
            if cursor is None:
                return self._sequence, ()
            if cursor > self._sequence or cursor < self._blocks[0][0] - 1:
                raise RuntimeError("Microphone buffer overrun")
            return self._sequence, tuple(block for seq, block in self._blocks if seq > cursor)

    def latest_block(self) -> tuple[float, np.ndarray]:
        sample = self._sample
        if isinstance(sample, Exception):
            raise RuntimeError(f"Microphone capture failed: {sample}") from sample
        if sample is None or monotonic() - sample[0] > 1:
            raise RuntimeError("No recent microphone samples")
        return sample
