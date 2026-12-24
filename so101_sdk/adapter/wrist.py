"""Expose the follower's USB camera independently of laptop audio."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

from behavior_adapter import schemas

from ..laptop import Camera, Snapshot


class WristSession:
    def __init__(self, camera: Camera) -> None:
        self.camera = camera
        self.closed = False

    def latest(self, stream: str) -> tuple:
        if self.closed or stream != "camera.rgb":
            raise ValueError("Inactive or unknown stream")
        return self.camera.latest_frame()

    def start(self, name: str, arguments: dict) -> Snapshot:
        if name != "capture_frame" or arguments != {}:
            raise ValueError("Unknown operation or invalid arguments")
        stamp, frame = self.latest("camera.rgb")
        return Snapshot(frame, timestamp=stamp)


class WristProvider:
    def __init__(self, camera: Camera) -> None:
        self.camera = camera
        self._lock = Lock()

    def describe(self) -> dict:
        return {
            "version": 1,
            "robot_id": "so101",
            "provider": "wrist",
            "resources": ["camera.rgb"],
            "streams": {
                "camera.rgb": {
                    "output": schemas.BGR8,
                    "claims": {"camera.rgb": "read"},
                    "motion_resource": "arm.motion",
                },
            },
            "operations": {
                "capture_frame": {
                    "input": schemas.EMPTY,
                    "output": schemas.TIMESTAMPED_PNG,
                    "claims": {"camera.rgb": "read"},
                },
            },
        }

    @contextmanager
    def open(self) -> Iterator[WristSession]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Wrist camera already open")
        try:
            with self.camera.open():
                session = WristSession(self.camera)
                try:
                    yield session
                finally:
                    session.closed = True
        finally:
            self._lock.release()
