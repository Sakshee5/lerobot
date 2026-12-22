"""Start from measured feedback and release only at the taught support."""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..arm import Arm
from ..motions import DROOP, JOINTS, NEUTRAL, Pose, frames
from . import GRIPPER_CLOSED, GRIPPER_OPEN, Backend

if TYPE_CHECKING:
    from lerobot.robots.so_follower import SO101Follower

logger = logging.getLogger(__name__)


def _tracking_error(actual: Pose, goal: Pose) -> str:
    joint = max(JOINTS, key=lambda key: abs(getattr(actual, key) - getattr(goal, key)))
    return f"{joint} at {getattr(actual, joint):.1f}°, expected {getattr(goal, joint):.1f}°"


def _check_power(robot: "SO101Follower", enabled: bool) -> None:
    bus = robot.bus
    if bus.sync_read("Status", normalize=False) != dict.fromkeys(JOINTS, 0):
        raise RuntimeError("SO-101 motor fault")
    if bus.sync_read("Torque_Enable", normalize=False) != dict.fromkeys(JOINTS, int(enabled)):
        raise RuntimeError(f"Expected all six motors with torque {'on' if enabled else 'off'}")


def _validate_ticks(robot: "SO101Follower", ticks: dict[str, int], label: str) -> None:
    # Check raw feedback before normalization can mask an out-of-range gripper.
    for key in JOINTS:
        calibration = robot.calibration[key]
        if not calibration.range_min <= ticks[key] <= calibration.range_max:
            raise ValueError(f"{key} {label} outside calibration")


def _read_ticks(robot: "SO101Follower") -> dict[str, int]:
    ticks = robot.bus.sync_read("Present_Position", normalize=False)
    _validate_ticks(robot, ticks, "reading")
    return ticks


def _park_pose(robot: "SO101Follower", ticks: dict[str, int]) -> Pose:
    """Decode the taught destination in the same units as LeRobot feedback."""
    _validate_ticks(robot, ticks, "park position")
    angles = {}
    for key, calibration in robot.calibration.items():
        low, high = calibration.range_min, calibration.range_max
        if key == "gripper":
            opening = (ticks[key] - low) / (high - low)
            if calibration.drive_mode:
                opening = 1 - opening
            angles[key] = GRIPPER_CLOSED + opening * (GRIPPER_OPEN - GRIPPER_CLOSED)
        else:
            last_tick = robot.bus.resolution(robot.bus.motors[key].model) - 1
            angles[key] = (ticks[key] - (low + high) / 2) * 360 / last_tick
    return Pose(**angles)


def _verify_park(robot: "SO101Follower", park_ticks: dict[str, int]) -> None:
    """Require a stable raw reading near the support on all six axes."""
    first = _read_ticks(robot)
    for _ in range(5):
        time.sleep(0.04)
        _check_power(robot, True)
        ticks = _read_ticks(robot)
        for key in JOINTS:
            if abs(ticks[key] - park_ticks[key]) > 11 or abs(ticks[key] - first[key]) > 2:
                raise RuntimeError(f"{key} is not settled at its supported park position")


def _transition(robot: "SO101Follower", backend: Backend, target: Pose) -> None:
    """Bound the reference speed and require consecutive settled readings."""
    start = backend.read()
    backend.action(target)
    distance = start.distance(target)
    # Cubic smoothstep has peak slope 1.5. Limit travel to 18 model degrees/s.
    duration = distance * 1.5 / 18
    since = previous = time.monotonic()
    progress = 0.0
    goal = start
    settled = 0
    while True:
        _check_power(robot, True)
        actual = backend.read()
        now = time.monotonic()
        lag = actual.distance(goal)
        if lag > 5:
            raise RuntimeError(f"SO-101 stopped tracking the transition. {_tracking_error(actual, goal)}")
        if now - since > duration + 2:
            raise TimeoutError(f"SO-101 did not settle. {_tracking_error(actual, goal)}")
        # Let the slowest joint catch up without skipping ahead after a pause.
        if lag <= 1.5:
            progress += min(now - previous, 0.03)
        previous = now
        goal = target if progress >= duration else start.blend(target, progress / duration)
        if progress >= duration and actual.distance(target) <= 1:
            settled += 1
            if settled >= 5:
                return
        else:
            settled = 0
        if distance > 0.05:
            backend.move(goal)
        time.sleep(0.02)


def _check_still(now: dict[str, int], ticks: dict[str, int]) -> None:
    if any(abs(now[k] - ticks[k]) > 2 for k in JOINTS):
        raise RuntimeError("Arm moved before startup")


def stationary_ticks(robot: "SO101Follower") -> dict[str, int]:
    """Check stability and position mode while all six motors are passive."""
    _check_power(robot, False)
    if robot.bus.sync_read("Operating_Mode", normalize=False) != dict.fromkeys(JOINTS, 0):
        raise RuntimeError("Every SO-101 motor must already be in position mode")
    ticks = _read_ticks(robot)
    for _ in range(10):
        time.sleep(0.04)
        _check_still(_read_ticks(robot), ticks)
    _check_power(robot, False)
    return ticks


@contextmanager
def powered_session(robot: "SO101Follower", backend: Backend, park_ticks: dict[str, int]) -> Iterator[Arm]:
    """Preload the measured pose before enable. Only a verified return permits release."""
    bus = robot.bus
    now = stationary_ticks(robot)
    backend.read()
    park = _park_pose(robot, park_ticks)
    for target in (NEUTRAL, DROOP, park):
        backend.action(target)
    # A previous session's goal may be far from the physical arm.
    bus.sync_write("Goal_Position", now, normalize=False)
    if bus.sync_read("Goal_Position", normalize=False) != now:
        raise RuntimeError("Could not verify starting targets")
    _check_still(_read_ticks(robot), now)
    released = False
    try:
        bus.enable_torque()
        _transition(robot, backend, NEUTRAL)
        arm = Arm(backend=backend)
        try:
            yield arm
        finally:
            arm.stop()
            if arm.faulted:
                raise RuntimeError("Arm faulted, cannot automatically park")
            # Follow the same fold and wrist motion as Studio, at parking speed.
            for _, waypoint in frames("droop", backend.read(), {}):
                _transition(robot, backend, waypoint)
            _transition(robot, backend, park)
            _verify_park(robot, park_ticks)
            bus.disable_torque(num_retry=3)
            _check_power(robot, False)
            released = True
    finally:
        if not released:
            logger.error("SO-101 torque may still be on. Keep clear and check motor power.")
