"""Map the SO-101 SDK's laptop API to controller streams and operations."""

from collections.abc import Iterator
from contextlib import contextmanager

from ..laptop import Laptop, Playback, Snapshot


class LaptopSession:
    def __init__(self, laptop: Laptop) -> None:
        self.laptop = laptop
        self.closed = False

    def adopt_rest(self) -> bool:
        if self.closed:
            raise ValueError("Inactive session")
        return self.laptop.resting

    def set_rest(self, enabled: bool) -> None:
        if self.closed or type(enabled) is not bool:
            raise ValueError("Inactive session or invalid rest mode")
        self.laptop.set_rest(enabled)

    def latest(self, stream: str) -> tuple:
        if not self.closed:
            if stream == "camera.rgb":
                return self.laptop.latest_frame()
            if stream == "audio.input":
                return self.laptop.latest_block()
        raise ValueError("Inactive or unknown stream")

    def read_since(self, stream: str, cursor: int | None) -> tuple[int, tuple]:
        if self.closed or stream != "audio.input":
            raise ValueError("Inactive or unordered stream")
        return self.laptop.read_since(cursor)

    def start(self, name: str, arguments: dict) -> Playback | Snapshot:
        if self.closed or not isinstance(arguments, dict):
            raise ValueError("Inactive session or invalid arguments")
        if name == "capture_frame" and not arguments:
            return self.laptop.capture_frame()
        if name == "play_audio" and arguments.keys() == {"samples"}:
            return self.laptop.play(arguments["samples"])
        if name == "stream_audio" and not arguments:
            return self.laptop.stream()
        raise ValueError("Unknown operation or invalid arguments")


class LaptopProvider:
    def __init__(self, laptop: Laptop) -> None:
        self.laptop = laptop

    def describe(self) -> dict:
        speaker = self.laptop.speaker
        return {
            "version": 1, "robot_id": "so101", "provider": "laptop", "rest_control": True,
            "resources": ["camera.rgb", "audio.input", "audio.output"],
            "streams": {
                "camera.rgb": {"output": "bgr8.v1", "claims": {"camera.rgb": "read"}},
                "audio.input": {
                    "output": "mono-f32.v1", "claims": {"audio.input": "read"},
                    "ordered": True, "sample_rate": self.laptop.microphone.sample_rate,
                },
            },
            "operations": {
                "capture_frame": {
                    "input": "empty.v1", "output": "timestamped-png.v1", "claims": {"camera.rgb": "read"},
                },
                "play_audio": {
                    "input": "mono-f32.v1", "output": "empty.v1", "claims": {"audio.output": "write"},
                    "sample_rate": speaker.sample_rate,
                },
                "stream_audio": {
                    "input": "empty.v1", "output": "audio-stream.v1", "claims": {"audio.output": "write"},
                    "sample_rate": speaker.sample_rate, "drainable": speaker.drainable,
                },
            },
        }

    @contextmanager
    def open(self) -> Iterator[LaptopSession]:
        with self.laptop.open() as laptop:
            session = LaptopSession(laptop)
            try:
                yield session
            finally:
                session.closed = True
