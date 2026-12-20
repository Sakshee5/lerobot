"""Map the SO-101 SDK's laptop API to controller streams and operations."""

from collections.abc import Iterator
from contextlib import contextmanager

from behavior_adapter import schemas

from ..laptop import Laptop, Playback, Snapshot


class LaptopSession:
    """Translate a single client's stream and audio requests."""

    def __init__(self, laptop: Laptop) -> None:
        """Bind this session to the open laptop."""
        self.laptop = laptop
        self.closed = False

    def adopt_rest(self) -> bool:
        """Report the SDK's current rest state."""
        if self.closed:
            raise ValueError("Inactive session")
        return self.laptop.resting

    def set_rest(self, enabled: bool) -> None:
        """Suspend or resume the laptop peripherals."""
        if self.closed or type(enabled) is not bool:
            raise ValueError("Inactive session or invalid rest mode")
        self.laptop.set_rest(enabled)

    def latest(self, stream: str) -> tuple:
        """Read the newest timestamped camera frame or microphone block."""
        if not self.closed:
            if stream == "camera.rgb":
                return self.laptop.latest_frame()
            if stream == "audio.input":
                return self.laptop.latest_block()
        raise ValueError("Inactive or unknown stream")

    def read_since(self, stream: str, cursor: int | None) -> tuple[int, tuple]:
        """Read ordered microphone blocks after the supplied cursor."""
        if self.closed or stream != "audio.input":
            raise ValueError("Inactive or unordered stream")
        return self.laptop.read_since(cursor)

    def start(self, name: str, arguments: dict) -> Playback | Snapshot:
        """Dispatch a snapshot or speaker request to the SDK."""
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
    """Publish the laptop's camera, microphone and speaker together."""

    def __init__(self, laptop: Laptop) -> None:
        """Keep the configured devices closed until the session needs them."""
        self.laptop = laptop

    def describe(self) -> dict:
        """Describe the available streams, operations and audio rates."""
        speaker = self.laptop.speaker
        return {
            "version": 1,
            "robot_id": "so101",
            "provider": "laptop",
            "rest_control": True,
            "resources": ["camera.rgb", "audio.input", "audio.output"],
            "streams": {
                "camera.rgb": {"output": schemas.BGR8, "claims": {"camera.rgb": "read"}},
                "audio.input": {
                    "output": schemas.MONO_F32,
                    "claims": {"audio.input": "read"},
                    "ordered": True,
                    "sample_rate": self.laptop.microphone.sample_rate,
                },
            },
            "operations": {
                "capture_frame": {
                    "input": schemas.EMPTY,
                    "output": schemas.TIMESTAMPED_PNG,
                    "claims": {"camera.rgb": "read"},
                },
                "play_audio": {
                    "input": schemas.MONO_F32,
                    "output": schemas.EMPTY,
                    "claims": {"audio.output": "write"},
                    "sample_rate": speaker.sample_rate,
                },
                "stream_audio": {
                    "input": schemas.EMPTY,
                    "output": schemas.AUDIO_STREAM,
                    "claims": {"audio.output": "write"},
                    "sample_rate": speaker.sample_rate,
                    "drainable": speaker.drainable,
                },
            },
        }

    @contextmanager
    def open(self) -> Iterator[LaptopSession]:
        """Release the client's devices on exit, including after a failed operation."""
        with self.laptop.open() as laptop:
            session = LaptopSession(laptop)
            try:
                yield session
            finally:
                session.closed = True
