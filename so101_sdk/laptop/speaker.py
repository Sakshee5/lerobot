from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Lock
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .driver import _driver


def _samples(samples: ArrayLike) -> np.ndarray:
    data = np.array(samples, dtype=np.float32, copy=True)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all() or np.abs(data).max() > 1:
        raise ValueError("Expected mono samples between -1 and 1")
    return data


class Playback:
    def __init__(self, settings: dict, samples: np.ndarray | None) -> None:
        sd = _driver()
        streaming = samples is None
        self._queue = deque() if streaming else None
        self._queue_lock = Lock()
        self._queued = 0
        self._rendered = 0
        self._sealed = False
        self._limit = 4 * settings["samplerate"]
        self._done = Event()
        self._cancel_lock = Lock()
        self.cancelled = False
        self._error = None
        position = 0

        def render(out: np.ndarray, frames: int, timing: object, status: Any) -> None:
            nonlocal position
            try:
                out.fill(0)
                if status and (status.output_underflow or status.output_overflow):
                    raise RuntimeError(str(status))
                if streaming:
                    complete = self._render(out, frames)
                else:
                    chunk = samples[position:position + frames]
                    out[:len(chunk), 0] = chunk
                    position += len(chunk)
                    complete = position == len(samples)
            except Exception as exc:
                self._error = exc
                raise sd.CallbackAbort from exc
            if complete:
                raise sd.CallbackStop

        def finished() -> None:
            incomplete = (not self._sealed or self._queued > 0) if streaming else position < len(samples)
            if not self.cancelled and self._error is None and incomplete:
                self._error = RuntimeError("Stream stopped before all samples played")
            self._done.set()

        self._stream = sd.OutputStream(**settings, callback=render, finished_callback=finished)
        try:
            self._stream.start()
        except BaseException:
            self._stream.close()
            raise

    def append(self, samples: ArrayLike) -> None:
        data = _samples(samples)
        with self._queue_lock:
            if self._queue is None or self.cancelled or self.done or self._sealed:
                raise RuntimeError("No active audio stream")
            if self._queued + data.size > self._limit:
                raise BufferError("Speaker buffer full")
            self._queue.append(data)
            self._queued += data.size

    def finish(self) -> None:
        """Seal input. Only the device's finished callback confirms playback."""
        with self._queue_lock:
            if self._queue is None or self.cancelled:
                raise RuntimeError("No active audio stream")
            self._sealed = True

    def flush(self) -> None:
        with self._queue_lock:
            if self._queue is None:
                raise RuntimeError("No audio stream")
            self._queue.clear()
            self._queued = 0

    def _render(self, out: np.ndarray, frames: int) -> bool:
        offset = 0
        with self._queue_lock:
            while self._queue and offset < frames:
                chunk = self._queue.popleft()
                count = min(len(chunk), frames - offset)
                out[offset:offset + count, 0] = chunk[:count]
                offset += count
                self._queued -= count
                if count < len(chunk):
                    self._queue.appendleft(chunk[count:])
            self._rendered += offset
            return self._sealed and not self._queue

    @property
    def done(self) -> bool:
        return self._done.is_set()

    def poll(self) -> dict:
        status = "completed" if self.done else "running"
        if self._error is not None:
            raise RuntimeError(f"Speaker playback failed: {self._error}") from self._error
        state = {"status": "cancelled" if self.cancelled else status, "result": {}}
        if self._queue is not None:
            with self._queue_lock:
                state.update(queued_frames=self._queued, rendered_frames=self._rendered,
                             available_frames=0 if self._sealed or self.cancelled else self._limit - self._queued)
        return state

    def cancel(self) -> None:
        with self._cancel_lock:
            if not self.done:
                self.cancelled = True
                if self._queue is not None:
                    self.flush()
                self._stream.abort()
                self._done.set()

    def close(self) -> None:
        try:
            self.cancel()
        finally:
            self._stream.close()


class Speaker:
    drainable = True

    def __init__(self, device: int | str | None = None, sample_rate: int = 48000) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self._open = False
        self._playback = None
        self._lock = Lock()

    def _settings(self) -> dict:
        return dict(device=self.device, samplerate=self.sample_rate, channels=1, dtype="float32")

    @contextmanager
    def open(self) -> Iterator["Speaker"]:
        if self._open:
            raise RuntimeError("Speaker already open")
        _driver().check_output_settings(**self._settings())
        self._open = True
        try:
            yield self
        finally:
            self._open = False
            if self._playback:
                self._playback.close()
                self._playback = None

    def play(self, samples: ArrayLike) -> Playback:
        with self._lock:
            return self._play(_samples(samples))

    def stream(self) -> Playback:
        with self._lock:
            return self._play(None)

    def stop(self) -> None:
        with self._lock:
            if self._playback is not None:
                self._playback.cancel()

    def _play(self, samples: np.ndarray | None) -> Playback:
        if not self._open:
            raise RuntimeError("Speaker is closed")
        if self._playback:
            self._playback.close()
            self._playback = None
        self._playback = Playback(self._settings(), samples)
        return self._playback
