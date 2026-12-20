"""Expose arm motion, posture and the optional read-only viewer."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from threading import Lock

from behavior_adapter import schemas

from ..arm import Arm
from ..motions import GESTURES, IMAGE_MOTIONS
from ..playback import Playback
from ..sim import viewer

INPUTS = {
    **dict.fromkeys(GESTURES, schemas.EMPTY),
    **dict.fromkeys(IMAGE_MOTIONS, schemas.IMAGE_POINT),
    "idle_shift": schemas.IDLE_SHIFT,
}


class ArmSession:
    """Translate controller requests during one arm session."""

    # Hardware playback advances only on explicit polls from its controller.
    background_poll = False

    def __init__(self, arm: Arm):
        """Bind the session to its provider's arm."""
        self.arm = arm
        self.closed = False

    def adopt_rest(self) -> bool:
        """Report whether this arm is already resting."""
        if self.closed:
            raise ValueError("Inactive session")
        return self.arm.resting

    def set_rest(self, enabled: bool) -> None:
        """Apply the controller's rest transition."""
        if self.closed or type(enabled) is not bool:
            raise ValueError("Inactive session or invalid rest mode")
        self.arm.set_rest(enabled)

    def latest(self, stream: str) -> tuple[float, dict]:
        """Read native joint diagnostics or the shared neutral posture flag."""
        if self.closed or stream not in ("arm.state", "body.posture"):
            raise ValueError("Inactive or unknown stream")
        stamp, state = self.arm.latest_state()
        if stream == "body.posture":
            return stamp, schemas.posture(state["is_neutral"])
        return stamp, state

    def start(self, name: str, arguments: dict) -> Playback:
        """Forward a declared operation to the arm."""
        if self.closed or name not in INPUTS:
            raise ValueError("Inactive or unknown operation")
        return self.arm.start(name, arguments)


class ArmProvider:
    """Advertise SO-101 capabilities to Behavior Controller."""

    def __init__(self, arm: Arm | Callable[[], AbstractContextManager[Arm]], port: int | None = None):
        """Defer hardware connection until open and reserve the viewer for simulation."""
        self._open_arm = (lambda: nullcontext(arm)) if isinstance(arm, Arm) else arm
        self.port = port if isinstance(arm, Arm) and arm.simulated else None
        self._lock = Lock()

    def describe(self) -> dict:
        """Describe motion claims, state streams and the optional viewer."""
        views = (
            []
            if self.port is None
            else [
                {
                    "id": "so101",
                    "type": "embed",
                    "title": "SO-101 simulator",
                    "placement": "primary",
                    "url": f"http://127.0.0.1:{self.port}/",
                    "controls": ["reset_view"],
                    "hint": "Drag to orbit, scroll to zoom",
                }
            ]
        )
        return {
            "version": 1,
            "robot_id": "so101",
            "provider": "arm",
            "rest_control": True,
            "resources": ["arm.motion", "arm.state"],
            "visualizations": views,
            "streams": {
                "arm.state": {"output": "so101-state.v1", "role": "state", "claims": {"arm.state": "read"}},
                "body.posture": {"output": schemas.POSTURE, "claims": {"arm.state": "read"}},
            },
            "operations": {
                name: {"input": schema, "output": schemas.PLAYBACK, "claims": {"arm.motion": "write"}}
                for name, schema in INPUTS.items()
            },
        }

    @contextmanager
    def open(self) -> Iterator[ArmSession]:
        """Stop active playback when the session closes."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Arm already open")
        try:
            with self._open_arm() as arm, viewer(arm, self.port):
                session = ArmSession(arm)
                try:
                    yield session
                finally:
                    session.closed = True
                    arm.stop()
        finally:
            self._lock.release()
