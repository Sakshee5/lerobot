"""Translate model degrees to the six LeRobot position features."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Protocol

from ..motions import JOINTS, Pose


class Follower(Protocol):
    """Subset of the LeRobot follower API used for joint playback."""

    def get_observation(self) -> dict:
        """Read current joint positions keyed by motor name plus .pos."""
        ...

    def send_action(self, action: dict[str, float]) -> dict:
        """Send joint targets and return the possibly clipped command."""
        ...


@dataclass(frozen=True)
class JointRange:
    """Two measured endpoints in model degrees and corresponding follower units."""

    low_deg: float
    high_deg: float
    at_low: float
    at_high: float

    def __post_init__(self) -> None:
        """Reject nonfinite or degenerate calibration endpoints."""
        values = self.low_deg, self.high_deg, self.at_low, self.at_high
        if not all(type(v) in (float, int) and isfinite(v) for v in values):
            raise ValueError("Expected finite joint endpoints")
        if self.low_deg >= self.high_deg or self.at_low == self.at_high:
            raise ValueError("Invalid joint range")

    @property
    def scale(self) -> float:
        """Return signed follower units per model degree."""
        return (self.at_high - self.at_low) / (self.high_deg - self.low_deg)

    def encode(self, angle: float) -> float:
        """Map a model angle into the verified follower interval."""
        if not self.low_deg <= angle <= self.high_deg:
            raise ValueError(f"Target outside verified range: {angle}")
        return self.at_low + (angle - self.low_deg) * self.scale

    def decode(self, value: float) -> float:
        """Convert measured follower units back to model degrees."""
        if type(value) not in (float, int) or not min(self.at_low, self.at_high) <= value <= max(
            self.at_low, self.at_high
        ):
            raise ValueError(f"Observation outside verified range: {value}")
        angle = self.low_deg + (value - self.at_low) / self.scale
        return min(self.high_deg, max(self.low_deg, angle))


def validate_ranges(ranges: Mapping[str, JointRange]) -> None:
    """Check a full mapping before constructing or connecting a follower."""
    if set(ranges) != set(JOINTS):
        raise ValueError("Expected ranges for all six SO-101 joints")
    for name, axis in ranges.items():
        if name == "gripper":
            if not all(0 <= value <= 100 for value in (axis.at_low, axis.at_high)):
                raise ValueError("LeRobot gripper positions must be between 0 and 100")
        elif not isclose(abs(axis.scale), 1.0):
            raise ValueError(f"Expected calibrated degrees for {name}")


class Backend:
    """Translate between gesture poses and the follower's position features."""

    simulated = False

    def __init__(self, follower: Follower, ranges: Mapping[str, JointRange]):
        """Require calibrated degrees on body joints and normalized gripper readings."""
        validate_ranges(ranges)
        self.ranges = dict(ranges)
        self.follower = follower

    def action(self, pose: Pose) -> dict[str, float]:
        """Encode a complete pose before any write."""
        return {f"{name}.pos": axis.encode(getattr(pose, name)) for name, axis in self.ranges.items()}

    def read(self) -> Pose:
        """Read measured positions independently of the last command."""
        obs = self.follower.get_observation()
        return Pose(**{name: axis.decode(obs[f"{name}.pos"]) for name, axis in self.ranges.items()})

    def move(self, pose: Pose) -> None:
        """Issue a target without assuming it was reached."""
        self.follower.send_action(self.action(pose))

    def hold(self) -> None:
        """Request that the follower maintain the current measured position."""
        self.move(self.read())
