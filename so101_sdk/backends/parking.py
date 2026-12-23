"""Start from measured feedback and release only at the taught support."""

import logging
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from ..arm import Arm
from ..motions import DROOP, JOINTS, Pose, frames
from ..playback import MOTION_HZ
from . import GRIPPER_CLOSED, GRIPPER_OPEN, Backend

if TYPE_CHECKING:
    from lerobot.robots.so_follower import SO101Follower

logger = logging.getLogger(__name__)

_PEAK_SPEED = 18.0  # model degrees per second
_SLOWDOWN_START = 1.25
_MAX_LEAD = 2.0
_RATE_TIME_CONSTANT = 0.1  # seconds
_STARTUP_TRAVEL_LIMIT = 17.0  # Leave time for settling and preflight in the 20 s open request.

# Three parking segments, each at most 254 degrees (180 + the largest Droop angle).
# At 18 deg/s and 1.5x cubic peak speed, allow 64 s travel, 12 s total deadline
# and settling margins, plus time for cancellation, register checks and disconnect.
PARKING_TIMEOUT_S = 90


def _tracking_error(actual: Pose, goal: Pose) -> str:
    joint = max(JOINTS, key=lambda key: abs(getattr(actual, key) - getattr(goal, key)))
    return f"{joint} at {getattr(actual, joint):.1f}°, expected {getattr(goal, joint):.1f}°"


def _tracking_lag(actual: Pose, goal: Pose) -> float:
    lag = actual.distance(goal)
    if lag > 5:
        raise RuntimeError(f"SO-101 stopped tracking the transition. {_tracking_error(actual, goal)}")
    return lag


def _register(robot: "SO101Follower", name: str) -> dict[str, int]:
    """Use the follower's normal transport retries for raw reads as well."""
    return robot.bus.sync_read(name, normalize=False, num_retry=robot.config.num_read_retries)


def _check_power(robot: "SO101Follower", enabled: bool) -> None:
    if _register(robot, "Status") != dict.fromkeys(JOINTS, 0):
        raise RuntimeError("SO-101 motor fault")
    if _register(robot, "Torque_Enable") != dict.fromkeys(JOINTS, int(enabled)):
        raise RuntimeError(f"Expected all six motors with torque {'on' if enabled else 'off'}")


def _validate_ticks(robot: "SO101Follower", ticks: dict[str, int], label: str) -> None:
    # Check raw feedback before normalization can mask an out-of-range gripper.
    for key in JOINTS:
        calibration = robot.calibration[key]
        if not calibration.range_min <= ticks[key] <= calibration.range_max:
            raise ValueError(f"{key} {label} outside calibration")


def _read_ticks(robot: "SO101Follower") -> dict[str, int]:
    ticks = _register(robot, "Present_Position")
    _validate_ticks(robot, ticks, "reading")
    return ticks


def _position_ticks(robot: "SO101Follower", *, powered: bool) -> dict[str, int]:
    """Check power and position mode before using the raw encoder readings."""
    _check_power(robot, powered)
    if _register(robot, "Operating_Mode") != dict.fromkeys(JOINTS, 0):
        raise RuntimeError("Expected position mode on all six motors")
    return _read_ticks(robot)


def _verify_settled(
    robot: "SO101Follower", first: dict[str, int], target: dict[str, int], *,
    interval: float, tolerance: int, label: str,
) -> None:
    """Check both absolute position and drift from the first reading."""
    for _ in range(5):
        time.sleep(interval)
        _check_power(robot, True)
        ticks = _read_ticks(robot)
        for key in JOINTS:
            if abs(ticks[key] - target[key]) > tolerance or abs(ticks[key] - first[key]) > 2:
                raise RuntimeError(f"{key} is not settled at its {label}")


def check_gesture_health(robot: "SO101Follower", *, holding: bool = False) -> None:
    """Check motor state and verify a requested hold before releasing motion ownership."""
    first = _position_ticks(robot, powered=True)
    if holding:
        _verify_settled(
            robot, first, _register(robot, "Goal_Position"), interval=0.02, tolerance=2, label="hold target",
        )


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


def _transition(
    robot: "SO101Follower", backend: Backend, target: Pose, name: str, *, startup: bool = False,
) -> None:
    """Bound the reference speed and require consecutive settled readings."""
    start = backend.read()
    backend.action(target)
    distance = start.distance(target)
    # Cubic smoothstep has peak slope 1.5.
    duration = distance * 1.5 / _PEAK_SPEED
    trace = backend.measurements
    if trace:
        trace.begin(name, duration)
    try:
        _follow(robot, backend, start, target, duration, startup=startup)
    except Exception as exc:
        if trace:
            trace.end("failed", exc)
        raise
    if trace:
        trace.end("completed")


def _pace(dt: float, lag: float, rate: float) -> tuple[float, float]:
    """Return trajectory time to advance and the filtered rate shared by all joints."""
    dt = min(dt, 0.03)
    headroom = max(0.0, _MAX_LEAD - lag)
    desired = min(1.0, headroom / (_MAX_LEAD - _SLOWDOWN_START))
    rate += (desired - rate) * dt / (_RATE_TIME_CONSTANT + dt)
    # Limit the next step even if feedback stops before the filter slows down.
    return min(dt * rate, headroom / _PEAK_SPEED), rate


def _follow(
    robot: "SO101Follower", backend: Backend, start: Pose, target: Pose, duration: float, *, startup: bool,
) -> None:
    best_error = start.distance(target)
    moving = best_error > 0.05
    since = previous = time.monotonic()
    next_sample = since
    deadline = since + duration + 2
    if startup:
        deadline = min(deadline, since + _STARTUP_TRAVEL_LIMIT)
    progress = 0.0
    rate = 1.0
    goal = start
    while True:
        _check_power(robot, True)
        actual = backend.read()
        now = time.monotonic()
        lag = _tracking_lag(actual, goal)
        if now > deadline:
            raise TimeoutError(f"SO-101 transition timed out. {_tracking_error(actual, goal)}")
        error = actual.distance(target)
        if startup and best_error - error >= 0.1:
            best_error = error
            deadline = min(since + _STARTUP_TRAVEL_LIMIT, max(deadline, now + 2))
        step, rate = _pace(now - previous, lag, rate)
        progress += step
        previous = now
        goal = target if progress >= duration else start.blend(target, progress / duration)
        if moving:
            backend.move(goal)
        if progress >= duration:
            break
        # Include serial I/O in the period. Never burst through missed samples.
        next_sample += 1 / MOTION_HZ
        finished = time.monotonic()
        if next_sample <= finished:
            next_sample = finished + 1 / MOTION_HZ
        time.sleep(next_sample - finished)

    actual, wait = _settle(robot, backend, start, target, moving=moving, startup=startup)
    if backend.measurements:
        backend.measurements.keyframe(1, duration, wait, actual, target)


def _settle(
    robot: "SO101Follower", backend: Backend, start: Pose, target: Pose, *, moving: bool, startup: bool,
) -> tuple[Pose, float]:
    """Count only feedback sampled after the final command."""
    elbow_start_error = abs(start.elbow_flex - target.elbow_flex)
    samples: deque[Pose] = deque(maxlen=5)
    wait_since = time.monotonic()
    while True:
        time.sleep(0.02)
        _check_power(robot, True)
        actual = backend.read()
        wait = time.monotonic() - wait_since
        _tracking_lag(actual, target)
        samples.append(actual)
        if wait <= 2 and len(samples) == 5 and all(p.distance(target) <= 1 for p in samples):
            return actual, wait
        if wait >= 2:
            # Allow a small static elbow offset only after measured progress toward Neutral.
            if (
                startup
                and wait <= 2.1
                and len(samples) == 5
                and elbow_start_error - abs(actual.elbow_flex - target.elbow_flex) >= 0.1
                and all(backend.is_neutral(p) and p.distance(samples[0]) <= 0.18 for p in samples)
            ):
                return actual, wait
            raise TimeoutError(f"SO-101 did not settle. {_tracking_error(actual, target)}")
        if moving:
            backend.move(target)


def _check_still(now: dict[str, int], ticks: dict[str, int]) -> None:
    if any(abs(now[k] - ticks[k]) > 2 for k in JOINTS):
        raise RuntimeError("Arm moved before startup")


def stationary_ticks(robot: "SO101Follower") -> dict[str, int]:
    """Check stability and position mode while all six motors are passive."""
    ticks = _position_ticks(robot, powered=False)
    for _ in range(10):
        time.sleep(0.04)
        _check_still(_read_ticks(robot), ticks)
    _check_power(robot, False)
    return ticks


@contextmanager
def powered_session(robot: "SO101Follower", backend: Backend, park_ticks: dict[str, int]) -> Iterator[Arm]:
    """Start at the measured pose. Only a verified return permits release."""
    bus = robot.bus
    now = stationary_ticks(robot)
    backend.read()
    park = _park_pose(robot, park_ticks)
    for target in (backend.neutral, DROOP, park):
        backend.action(target)
    released = False
    try:
        # The goal write itself can energize the servos before explicit enable.
        bus.sync_write("Goal_Position", now, normalize=False)
        if _register(robot, "Goal_Position") != now:
            raise RuntimeError("Could not verify starting targets")
        _check_still(_read_ticks(robot), now)
        bus.enable_torque()
        _transition(robot, backend, backend.neutral, "startup_neutral", startup=True)
        arm = Arm(clock=time.monotonic, backend=backend)
        try:
            yield arm
        finally:
            arm.stop()
            if arm.faulted:
                raise RuntimeError("Arm faulted, cannot automatically park")
            # Follow the same fold and wrist motion as Studio, at parking speed.
            for index, (_, waypoint) in enumerate(frames("droop", backend.read(), {}), 1):
                _transition(robot, backend, waypoint, f"shutdown_droop_{index}")
            _transition(robot, backend, park, "shutdown_park")
            _verify_settled(
                robot, _read_ticks(robot), park_ticks, interval=0.04, tolerance=11, label="supported park position",
            )
            bus.disable_torque(num_retry=3)
            _check_power(robot, False)
            released = True
    finally:
        if not released:
            logger.error("SO-101 torque may still be on. Keep clear and check motor power.")
