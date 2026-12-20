"""SO-101 laptop peripherals. Open each device on first use in a session."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from threading import Lock

from numpy.typing import ArrayLike

from .microphone import Microphone
from .snapshot import Snapshot
from .speaker import Playback, Speaker
from .webcam import Camera

__all__ = ["Camera", "Laptop", "Microphone", "Playback", "Snapshot", "Speaker"]


@dataclass
class Laptop:
    camera: Camera = field(default_factory=Camera)
    microphone: Microphone = field(default_factory=Microphone)
    speaker: Speaker = field(default_factory=Speaker)

    def __post_init__(self) -> None:
        self._lock = Lock()
        self.resting = False
        self._stack: ExitStack | None = None
        self._active: set[Camera | Microphone | Speaker] = set()

    @contextmanager
    def open(self) -> Iterator["Laptop"]:
        with self._lock:
            if self._stack is not None:
                raise RuntimeError("Laptop already open")
            self._stack = ExitStack()
        try:
            yield self
        finally:
            with self._lock:
                stack, self._stack = self._stack, None
                self._active.clear()
                stack.close()

    def set_rest(self, enabled: bool) -> None:
        """Suspend all devices. On wake they reopen on first use."""
        with self._lock:
            if self._stack is None:
                raise RuntimeError("Laptop is closed")
            self.resting = enabled
            if enabled:
                self._active.clear()
                self._stack.close()

    @contextmanager
    def _using(self, device: Camera | Microphone | Speaker) -> Iterator[None]:
        with self._lock:
            if self._stack is None:
                raise RuntimeError("Laptop is closed")
            if self.resting:
                raise RuntimeError("Laptop is resting")
            if device not in self._active:
                self._stack.enter_context(device.open())
                self._active.add(device)
            yield

    def latest_frame(self) -> tuple:
        with self._using(self.camera):
            return self.camera.latest_frame()

    def capture_frame(self) -> Snapshot:
        timestamp, frame = self.latest_frame()
        return Snapshot(frame, timestamp=timestamp)

    def latest_block(self) -> tuple:
        with self._using(self.microphone):
            return self.microphone.latest_block()

    def read_since(self, cursor: int | None) -> tuple[int, tuple]:
        with self._using(self.microphone):
            return self.microphone.read_since(cursor)

    def play(self, samples: ArrayLike) -> Playback:
        with self._using(self.speaker):
            return self.speaker.play(samples)

    def stream(self) -> Playback:
        with self._using(self.speaker):
            return self.speaker.stream()
