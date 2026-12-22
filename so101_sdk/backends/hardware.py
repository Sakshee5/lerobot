"""Explicit, SDK-only access to a previously calibrated LeRobot SO-101 follower."""

from collections.abc import Iterator
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from ..arm import Arm
from ..measurements import record
from ..motions import JOINTS, NEUTRAL, Pose
from . import Backend
from .parking import check_gesture_health, powered_session, stationary_ticks

if TYPE_CHECKING:
    from lerobot.robots.so_follower import SO101Follower


class HardwareBackend(Backend):
    """Use the connected follower's raw registers for independent motor checks."""

    follower: "SO101Follower"

    def check_gesture_health(self, *, holding: bool = False) -> None:
        check_gesture_health(self.follower, holding=holding)


def _validate_device(port: str, robot_id: str) -> None:
    if not isinstance(port, str) or not isinstance(robot_id, str):
        raise ValueError("Provide a string port and calibration ID")
    if not port.strip() or not robot_id.strip() or any(c in robot_id for c in "/\\:"):
        raise ValueError("Provide a serial port and calibration ID")


def validate_hardware(
    *,
    port: str,
    robot_id: str,
    park_ticks: dict[str, int],
    max_relative_target: float | None = None,
) -> None:
    """Validate the explicit hardware selection without requiring a driver."""
    _validate_device(port, robot_id)
    if max_relative_target is not None and (
        type(max_relative_target) not in (int, float)
        or not isfinite(max_relative_target)
        or max_relative_target <= 0
    ):
        raise ValueError("Expected a positive LeRobot max_relative_target")
    if not isinstance(park_ticks, dict) or set(park_ticks) != set(JOINTS) or any(
        type(tick) is not int or not 0 <= tick <= 4095 for tick in park_ticks.values()
    ):
        raise ValueError("Expected six raw SO-101 joint readings in park_ticks")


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
def _connected(port: str, robot_id: str, max_relative_target: float | None) -> Iterator[tuple["SO101Follower", Backend]]:
    # Only hardware installations need the LeRobot ML and serial dependencies.
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError as exc:
        raise RuntimeError("Install the SO-101 hardware extra and LeRobot with Python 3.12") from exc

    config = SO101FollowerConfig(
        port=port, id=robot_id, use_degrees=True, max_relative_target=max_relative_target,
        disable_torque_on_disconnect=False,
    )
    robot = SO101Follower(config)
    backend = HardwareBackend(robot, _body_limits(robot), max_relative_target=max_relative_target)
    # Follower.connect() enables torque during configuration, before we can check
    # calibration or preload the starting goals. Use the configured bus directly.
    robot.bus.connect()
    try:
        if not robot.is_calibrated:
            raise RuntimeError("Stored calibration does not match this follower")
        yield robot, backend
    finally:
        robot.disconnect()


def read_park(port: str, robot_id: str) -> dict[str, int]:
    """Measure a supported follower without enabling or disabling any motors."""
    _validate_device(port, robot_id)
    with _connected(port, robot_id, None) as (robot, backend):
        ticks = stationary_ticks(robot)
        backend.read()
        return ticks


@contextmanager
def open_hardware(
    *,
    port: str,
    robot_id: str,
    park_ticks: dict[str, int],
    max_relative_target: float | None = None,
    measurements: Path | None = None,
    neutral: Pose = NEUTRAL,
) -> Iterator[Arm]:
    """Open one known follower. Never discover a port or run interactive calibration."""
    validate_hardware(port=port, robot_id=robot_id, max_relative_target=max_relative_target, park_ticks=park_ticks)

    limit = None if max_relative_target is None else float(max_relative_target)
    with record(measurements) as trace, _connected(port, robot_id, limit) as (robot, backend):
        backend.neutral = neutral
        backend.measurements = trace
        with powered_session(robot, backend, park_ticks) as arm:
            yield arm
