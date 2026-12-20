"""Explicit, SDK-only access to a previously calibrated LeRobot SO-101 follower."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from math import isfinite

from ..arm import Arm
from ..motions import JOINTS
from . import Backend, JointRange, validate_ranges


def validate_hardware(
    *,
    port: str,
    robot_id: str,
    ranges: Mapping[str, JointRange],
    max_relative_target: float,
) -> None:
    """Validate the explicit hardware selection without requiring a driver."""
    if not isinstance(port, str) or not isinstance(robot_id, str):
        raise ValueError("Provide a string port and calibration ID")
    if not port.strip() or not robot_id.strip() or any(c in robot_id for c in "/\\:"):
        raise ValueError("Provide a serial port and calibration ID")
    if (
        type(max_relative_target) not in (int, float)
        or not isfinite(max_relative_target)
        or not 0 < max_relative_target <= 5
    ):
        raise ValueError("Expected a positive relative target limit of at most 5 follower units")
    validate_ranges(ranges)


@contextmanager
def open_hardware(
    *,
    port: str,
    robot_id: str,
    ranges: Mapping[str, JointRange],
    max_relative_target: float,
) -> Iterator[Arm]:
    """Open one known follower. Never discover a port or run interactive calibration."""
    validate_hardware(port=port, robot_id=robot_id, ranges=ranges, max_relative_target=max_relative_target)

    # Only hardware installations need the LeRobot ML and serial dependencies.
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as exc:
        raise RuntimeError("Install the SO-101 hardware extra and LeRobot with Python 3.12") from exc

    config = SO101FollowerConfig(
        port=port, id=robot_id, use_degrees=True, max_relative_target=float(max_relative_target)
    )
    robot = SO101Follower(config)
    backend = Backend(robot, ranges)
    if set(robot.calibration) != set(JOINTS):
        raise RuntimeError("Missing or incomplete SO-101 calibration")
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError("Stored calibration does not match this follower")
        backend.read()
        arm = Arm(backend=backend)
        try:
            yield arm
        finally:
            arm.stop()
    finally:
        if robot.is_connected:
            robot.disconnect()
