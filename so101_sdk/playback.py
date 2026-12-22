"""Shared time-based gesture playback."""

from dataclasses import replace
from math import copysign
from typing import TYPE_CHECKING, Any

from .motions import JOINTS, Pose, WristAim, frames

if TYPE_CHECKING:
    from .arm import Arm

MOTION_HZ = 56
_STABLE_TOLERANCE = 1.5
_RECOVERABLE_ERROR = 2.0


def _tangents(start: Pose, path: list[tuple[float, Pose]], loop: bool) -> list[tuple[float, ...]]:
    """Carry velocity across beats only while the joint keeps moving in the same direction."""
    rates = []
    before = start
    for seconds, after in path:
        rates.append(tuple((getattr(after, k) - getattr(before, k)) / seconds for k in JOINTS))
        before = after
    rest = (0.0,) * len(JOINTS)
    incoming = [rates[-1] if loop else rest, *rates]
    outgoing = [*rates, rates[0] if loop else rest]
    # Limiting both slopes to the smaller adjacent speed keeps each cubic inside its checked endpoints.
    return [
        tuple(min(a, b, key=abs) if a * b > 0 else 0.0 for a, b in zip(left, right, strict=True))
        for left, right in zip(incoming, outgoing, strict=True)
    ]


class Playback:
    """One cancellable trajectory tied to an arm."""

    def __init__(
        self, arm: "Arm", name: str, args: dict, start: Pose, now: float, *, wrist: WristAim | None = None
    ):
        """Build the trajectory starting from measured joint angles."""
        self.arm = arm
        self.name = name
        self.start = start
        self.since = now
        self.path = frames(name, start, args, wrist, neutral=arm.backend.neutral)
        self.tangents = _tangents(start, self.path, name == "sway")
        self.duration = sum(seconds for seconds, _ in self.path)
        self.elapsed = self.duration
        self.status = "running"

    def sample(self, now: float) -> tuple[Pose, bool]:
        """Return the interpolated pose and whether the final target is due."""
        elapsed = max(0.0, now - self.since)
        if self.name == "sway":
            elapsed %= self.duration
        elif elapsed >= self.duration:
            return self.path[-1][1], True
        for i, (seconds, _) in enumerate(self.path):
            if elapsed < seconds:
                return self._segment(i, elapsed), False
            elapsed -= seconds
        return self.path[-1][1], False

    def _segment(self, i: int, elapsed: float) -> Pose:
        """Cubic Hermite interpolation, with slopes in degrees per second."""
        before = self.path[i - 1][1] if i else self.start
        seconds, after = self.path[i]
        return before.blend(after, elapsed / seconds, seconds=seconds, slopes=(self.tangents[i], self.tangents[i + 1]))

    def _advance(self, now: float) -> bool:
        """Apply one simulator sample and report completion."""
        target, final = self.sample(now)
        self.arm.backend.move(target)
        return final

    def poll(self) -> dict:
        """Advance only this handle and report completion after feedback."""
        with self.arm.lock:
            if self.arm.active is self:
                self.arm._advance()
            result: dict[str, Any] = {"status": self.status}
            if self.status == "completed":
                result["result"] = {"action": self.name, "duration_s": self.elapsed}
            return result

    def cancel(self) -> None:
        """Hold the current pose without disturbing a newer motion."""
        with self.arm.lock:
            if self.arm.active is self:
                self.arm.stop()


class KeyframeMiss(TimeoutError):
    """A stable, bounded gesture miss that still requires a verified hold."""


class TrackedPlayback(Playback):
    """Keep each physical keyframe active until the follower reaches it."""

    def __init__(
        self, arm: "Arm", name: str, args: dict, start: Pose, now: float, *, wrist: WristAim | None = None
    ):
        super().__init__(arm, name, args, start, now, wrist=wrist)
        self.index = 0
        self.last_poll = now
        self.clipped = False
        self.command = start
        self._begin_segment(now, start)

    def _begin_segment(self, now: float, actual: Pose) -> None:
        seconds, endpoint = self.path[self.index]
        previous = self.path[self.index - 1][1] if self.index else self.start
        self.segment_start = now
        self.wait_since: float | None = None
        self.holding_pose = previous == endpoint
        # A held axis can inherit the accepted offset from the preceding keyframe.
        self.required_progress: dict[str, float] = {}
        for key in JOINTS:
            target = getattr(endpoint, key)
            initial = abs(getattr(actual, key) - target)
            if target != getattr(previous, key) and initial > _STABLE_TOLERANCE:
                self.required_progress[key] = initial
        self.stable_count = 0
        self.best_error = actual.distance(endpoint)
        self.deadline = now + seconds + 2.0

    def _settled_near(self, now: float, measured: Pose, endpoint: Pose) -> bool:
        """Check stable feedback and progress only where the segment requires travel."""
        error = measured.distance(endpoint)
        if error > _RECOVERABLE_ERROR:
            self.stable_count = 0
            return False
        for key, initial in self.required_progress.items():
            remaining = abs(getattr(measured, key) - getattr(endpoint, key))
            if remaining > 1.0 and initial - remaining < 0.1:
                self.stable_count = 0
                return False

        within_tolerance = error <= _STABLE_TOLERANCE
        if (
            not self.stable_count
            or now - self.last_sample > 0.1
            or within_tolerance != self.within_tolerance
            or measured.distance(self.stable_pose) > 0.18
        ):
            self.stable_pose = measured
            self.stable_since = now
            self.within_tolerance = within_tolerance
            self.stable_count = 0
        self.last_sample = now
        self.stable_count += 1
        return self.stable_count >= 5 and now - self.stable_since >= 0.08

    def _advance(self, now: float) -> bool:
        backend = self.arm.backend
        actual = backend.read()
        seconds, endpoint = self.path[self.index]
        if now > self.deadline:
            joint = max(JOINTS, key=lambda k: abs(getattr(actual, k) - getattr(endpoint, k)))
            detail = f"{self.name} at keyframe {self.index + 1}, {joint} error {actual.distance(endpoint):.2f}°"
            if self.wait_since is not None and self.stable_count and self._settled_near(now, actual, endpoint):
                raise KeyframeMiss(f"Missed target during {detail}")
            raise TimeoutError(f"Follower stalled during {detail}")

        # A paused controller must not jump straight to a distant target on resume.
        previous = self.last_poll
        self.last_poll = now
        if not self.arm.simulated:
            self.segment_start += max(0.0, now - previous - 0.1)
        due = self.segment_start + seconds
        at_end = now + 1e-9 >= due
        error = actual.distance(endpoint)
        if self.best_error - error >= 0.1:
            self.best_error = error
            self.deadline = max(self.deadline, now + 2.0)

        if at_end and self.wait_since is None:
            self.wait_since = now
        target = endpoint if at_end else self._segment(self.index, now - self.segment_start)
        # Scale all axes together before the driver would clip them independently.
        # A model degree of gripper travel is less than one percentage point.
        limit = backend.max_relative_target
        self.clipped = False
        if limit is not None:
            step = actual.distance(target)
            if step > limit:
                self.stable_count = 0
                self.clipped = True
                self.command = actual.interpolate(target, limit / step)
                backend.move(self.command)
                return False
        self.command = target
        backend.move(target)
        if not at_end:
            # The entire hold is already at its endpoint. Count that time once.
            if self.holding_pose:
                self._settled_near(now, actual, endpoint)
            return False
        measured = backend.read()
        if measured.distance(endpoint) > 1.0:
            if not self._settled_near(now, measured, endpoint) or not self.within_tolerance:
                return False
            backend.check_gesture_health()

        if backend.measurements and self.wait_since is not None:
            backend.measurements.keyframe(self.index + 1, seconds, now - self.wait_since, measured, endpoint)
        self.index += 1
        if self.index == len(self.path):
            if self.name != "sway":
                self.elapsed = now - self.since
                return True
            self.index = 0
        # Keep the simulator timeline across poll boundaries. If feedback took
        # extra polls to settle, give the next segment its full duration.
        self._begin_segment(due if previous + 1e-9 < due else now, measured)
        return False


class WristLook(TrackedPlayback):
    """Blend new image bearings into one polled, finite wrist trajectory."""

    def __init__(
        self, arm: "Arm", name: str, args: dict, start: Pose, now: float, *, wrist: WristAim,
    ):
        super().__init__(arm, name, args, start, now, wrist=wrist)
        self.wrist = wrist

    def _velocity(self, key: str, goal: Pose) -> float:
        # Derivative of the current Hermite segment with zero terminal velocity.
        t = (self.last_poll - self.segment_start) / self.duration
        rate = (getattr(self.path[0][1], key) - getattr(self.start, key)) / self.duration
        initial = self.tangents[0][JOINTS.index(key)]
        velocity = (1 - t) * (6 * t * rate + (1 - 3 * t) * initial)
        next_rate = (getattr(goal, key) - getattr(self.command, key)) / self.duration
        # Brake on reversals and keep the new curve within its checked endpoints.
        if velocity * next_rate <= 0:
            return 0.
        return copysign(min(abs(velocity), 1.5 * abs(next_rate)), velocity)

    def retarget(self, arguments: dict) -> None:
        """Use measured pan and flex without ratcheting gravity offsets into held joints."""
        with self.arm.lock:
            if self.arm.active is not self:
                raise ValueError("Inactive wrist motion")
            if self.wait_since is not None or self.clipped:
                return
            backend = self.arm.backend
            actual = backend.read()
            # Let existing feedback checks handle a lagging motor or a clipped command.
            if actual.distance(self.command) > _STABLE_TOLERANCE:
                return
            _, target = frames(self.name, actual, arguments, self.wrist)[0]
            goal = replace(self.command, shoulder_pan=target.shoulder_pan, wrist_flex=target.wrist_flex)
            if self.path[0][1].distance(goal) < .25:
                return
            backend.action(goal)
            self.arm.check_gesture_health()
            velocity = tuple(self._velocity(key, goal) for key in JOINTS)
            self.start = self.command
            self.path = [(self.duration, goal)]
            self.tangents = [velocity, (0.,) * len(JOINTS)]
            self._begin_segment(self.last_poll, actual)
