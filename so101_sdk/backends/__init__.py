"""Translate model degrees to the six LeRobot position features."""

from collections.abc import Mapping
from math import isfinite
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


# The URDF models jaw opening in degrees. LeRobot presents it as a percentage.
GRIPPER_CLOSED = -10.0
GRIPPER_OPEN = 100.0


class Backend:
    """Pass body angles through in degrees and convert only the gripper's units."""

    simulated = False

    def __init__(
        self,
        follower: Follower,
        limits: Mapping[str, tuple[float, float]],
        *,
        max_relative_target: float | None = None,
    ) -> None:
        """Accept the five body joint intervals from simulation or LeRobot."""
        if set(limits) != set(JOINTS) - {"gripper"}:
            raise ValueError("Expected the five SO-101 body joints")
        self.limits = {**limits, "gripper": (GRIPPER_CLOSED, GRIPPER_OPEN)}
        self.follower = follower
        self.max_relative_target = max_relative_target

    def _check(self, pose: Pose) -> None:
        for name, (low, high) in self.limits.items():
            angle = getattr(pose, name)
            if not low <= angle <= high:
                raise ValueError(f"{name} outside calibrated range: {angle}")

    def action(self, pose: Pose) -> dict[str, float]:
        """Check the complete pose before any write."""
        self._check(pose)
        action = {f"{name}.pos": getattr(pose, name) for name in JOINTS}
        action["gripper.pos"] = (pose.gripper - GRIPPER_CLOSED) * 100 / (GRIPPER_OPEN - GRIPPER_CLOSED)
        return action

    def read(self) -> Pose:
        """Read measured positions independently of the last command."""
        obs = self.follower.get_observation()
        values = {name: obs[f"{name}.pos"] for name in JOINTS}
        if any(type(v) not in (float, int) or not isfinite(v) for v in values.values()):
            raise ValueError("Invalid SO-101 feedback")
        values["gripper"] = GRIPPER_CLOSED + values["gripper"] * (GRIPPER_OPEN - GRIPPER_CLOSED) / 100
        pose = Pose(**values)
        self._check(pose)
        return pose

    def move(self, pose: Pose) -> None:
        """Issue a target without assuming it was reached."""
        self.follower.send_action(self.action(pose))

    def hold(self) -> None:
        """Request that the follower maintain the current measured position."""
        self.move(self.read())
