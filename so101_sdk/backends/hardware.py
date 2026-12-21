"""Explicit, SDK-only access to a previously calibrated LeRobot SO-101 follower."""

from collections.abc import Iterator
from contextlib import contextmanager
from math import isfinite
from typing import TYPE_CHECKING

from ..arm import Arm
from ..motions import JOINTS
from . import Backend

if TYPE_CHECKING:
    from lerobot.robots.so_follower import SO101Follower


def validate_hardware(
    *,
    port: str,
    robot_id: str,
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
        or max_relative_target <= 0
    ):
        raise ValueError("Expected a positive LeRobot max_relative_target")


def _body_limits(robot: "SO101Follower") -> dict[str, tuple[float, float]]:
    """Preflight poses against the saved LeRobot calibration in use_degrees mode."""
    if set(robot.calibration) != set(JOINTS):
        raise RuntimeError("Missing or incomplete SO-101 calibration")
    limits = {}
    for name, calibration in robot.calibration.items():
        motor = robot.bus.motors[name]
        last_tick = robot.bus.resolution(motor.model) - 1
        if calibration.id != motor.id or not 0 <= calibration.range_min < calibration.range_max <= last_tick:
            raise RuntimeError(f"Invalid LeRobot calibration for {name}")
        if name != "gripper":
            # LeRobot centers degrees on the midpoint of the recorded encoder interval.
            half_span = (calibration.range_max - calibration.range_min) * 180 / last_tick
            limits[name] = (-half_span, half_span)
    return limits


@contextmanager
def open_hardware(
    *,
    port: str,
    robot_id: str,
    max_relative_target: float,
) -> Iterator[Arm]:
    """Open one known follower. Never discover a port or run interactive calibration."""
    validate_hardware(port=port, robot_id=robot_id, max_relative_target=max_relative_target)

    # Only hardware installations need the LeRobot ML and serial dependencies.
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as exc:
        raise RuntimeError("Install the SO-101 hardware extra and LeRobot with Python 3.12") from exc

    config = SO101FollowerConfig(
        port=port, id=robot_id, use_degrees=True, max_relative_target=float(max_relative_target)
    )
    robot = SO101Follower(config)
    backend = Backend(robot, _body_limits(robot))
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
