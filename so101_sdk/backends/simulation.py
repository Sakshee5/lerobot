"""Instant position feedback with LeRobot's joint names and gripper units."""

from ..motions import NEUTRAL, Pose
from . import Backend

# Rounded inward from the pinned SO-101 model's revolute limits.
RANGES = {
    "shoulder_pan": (-109, 109),
    "shoulder_lift": (-100, 100),
    "elbow_flex": (-96, 96),
    "wrist_flex": (-94, 94),
    "wrist_roll": (-157, 162),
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

    def __init__(self, neutral: Pose = NEUTRAL) -> None:
        """Start at the same neutral pose used by the gesture library."""
        super().__init__(SimulatedFollower(), RANGES)
        self.neutral = neutral
        self.move(neutral)
