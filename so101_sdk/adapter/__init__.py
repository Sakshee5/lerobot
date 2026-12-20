"""Controller adapter. Discovery never opens peripherals, a socket, or a serial port."""

from collections.abc import Iterator
from contextlib import contextmanager

from ..arm import GESTURES, IMAGE_MOTIONS, Arm, Playback
from ..laptop import Laptop
from ..sim import viewer
from .laptop import LaptopProvider

__all__ = ["ArmProvider", "LaptopProvider", "connect"]

INPUTS = {
    **dict.fromkeys(GESTURES, "empty.v1"),
    **dict.fromkeys(IMAGE_MOTIONS, "image-point.v1"),
    "idle_shift": "idle-shift.v1",
}


class Session:
    def __init__(self, arm: Arm):
        self.arm = arm
        self.closed = False

    def adopt_rest(self) -> bool:
        if self.closed:
            raise ValueError("Inactive session")
        return self.arm.resting

    def set_rest(self, enabled: bool) -> None:
        if self.closed or type(enabled) is not bool:
            raise ValueError("Inactive session or invalid rest mode")
        self.arm.set_rest(enabled)

    def latest(self, stream: str) -> tuple[float, dict]:
        if self.closed or stream not in ("arm.state", "body.posture"):
            raise ValueError("Inactive or unknown stream")
        stamp, state = self.arm.latest_state()
        if stream == "body.posture":
            return stamp, {"is_neutral": state["is_neutral"]}
        return stamp, state

    def start(self, name: str, arguments: dict) -> Playback:
        if self.closed or name not in INPUTS:
            raise ValueError("Inactive or unknown operation")
        return self.arm.start(name, arguments)


class ArmProvider:
    def __init__(self, arm: Arm, port: int | None = None):
        self.arm = arm
        self.port = port
        self.opened = False

    def describe(self) -> dict:
        views = [] if self.port is None else [{
            "id": "so101", "type": "embed", "title": "SO-101 simulator", "placement": "primary",
            "url": f"http://127.0.0.1:{self.port}/", "controls": ["reset_view"],
            "hint": "Drag to orbit, scroll to zoom",
        }]
        return {
            "version": 1, "robot_id": "so101", "provider": "arm", "rest_control": True,
            "resources": ["arm.motion", "arm.state"], "visualizations": views,
            "streams": {
                "arm.state": {"output": "so101-state.v1", "role": "state", "claims": {"arm.state": "read"}},
                "body.posture": {"output": "posture.v1", "claims": {"arm.state": "read"}},
            },
            "operations": {
                name: {"input": schema, "output": "playback.v1", "claims": {"arm.motion": "write"}}
                for name, schema in INPUTS.items()
            },
        }

    @contextmanager
    def open(self) -> Iterator[Session]:
        if self.opened:
            raise RuntimeError("Arm already open")
        session = Session(self.arm)
        self.opened = True
        try:
            with viewer(self.arm, self.port):
                yield session
        finally:
            session.closed = True
            self.arm.stop()
            self.opened = False


def connect(robot_id: str, port: int | None, *, config: str) -> list:
    if robot_id != "so101" or config != "laptop":
        raise ValueError("Expected so101/laptop")
    return [ArmProvider(Arm(), port), LaptopProvider(Laptop())]
