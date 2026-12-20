"""Instant position feedback with LeRobot's joint names and gripper units."""

from ..motions import NEUTRAL
from . import Backend, JointRange

# Rounded inward from the pinned SO-101 model's revolute limits.
RANGES = {
    "shoulder_pan": JointRange(-109, 109, -109, 109),
    "shoulder_lift": JointRange(-100, 100, -100, 100),
    "elbow_flex": JointRange(-96, 96, -96, 96),
    "wrist_flex": JointRange(-94, 94, -94, 94),
    "wrist_roll": JointRange(-157, 162, -157, 162),
    "gripper": JointRange(-10, 100, 0, 100),
}


class SimulatedFollower:
    """In-memory LeRobot position interface with instantaneous tracking."""

    def __init__(self) -> None:
        """Create the joint state that Simulation initializes to neutral."""
        self.positions: dict[str, float] = {}

    def get_observation(self) -> dict[str, float]:
        """Return a snapshot that callers may modify."""
        return self.positions.copy()

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """Apply all joint positions immediately."""
        self.positions = action.copy()
        return self.positions.copy()


class Simulation(Backend):
    """Simulate playback using the model's ranges."""

    simulated = True

    def __init__(self) -> None:
        """Start at the same neutral pose used by the gesture library."""
        super().__init__(SimulatedFollower(), RANGES)
        self.move(NEUTRAL)
