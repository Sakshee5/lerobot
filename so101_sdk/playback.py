"""Shared time-based gesture playback."""

from typing import TYPE_CHECKING, Any

from .motions import JOINTS, Pose, frames

if TYPE_CHECKING:
    from .arm import Arm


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

    def __init__(self, arm: "Arm", name: str, args: dict, start: Pose, now: float):
        """Build the trajectory starting from measured joint angles."""
        self.arm = arm
        self.name = name
        self.start = start
        self.since = now
        self.path = frames(name, start, args)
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
        t = elapsed / seconds
        u = t * t * (3 - 2 * t)
        return Pose(*(
            getattr(before, key) + (getattr(after, key) - getattr(before, key)) * u
            + seconds * t * (1 - t) * ((1 - t) * v0 - t * v1)
            for key, v0, v1 in zip(JOINTS, self.tangents[i], self.tangents[i + 1], strict=True)
        ))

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


class TrackedPlayback(Playback):
    """Keep each physical keyframe active until the follower reaches it."""

    def __init__(self, arm: "Arm", name: str, args: dict, start: Pose, now: float):
        super().__init__(arm, name, args, start, now)
        self.index = 0
        self.last_poll = now
        self._begin_segment(now, start)

    def _begin_segment(self, now: float, actual: Pose) -> None:
        seconds, endpoint = self.path[self.index]
        self.segment_start = now
        self.best_error = actual.distance(endpoint)
        self.deadline = now + seconds + 2.0

    def _advance(self, now: float) -> bool:
        backend = self.arm.backend
        actual = backend.read()
        seconds, endpoint = self.path[self.index]
        if now > self.deadline:
            raise TimeoutError(f"Follower stalled during {self.name} at keyframe {self.index + 1}")

        # A paused controller must not jump straight to a distant target on resume.
        previous = self.last_poll
        self.last_poll = now
        self.segment_start += max(0.0, now - previous - 0.1)
        due = self.segment_start + seconds
        at_end = now + 1e-9 >= due
        error = actual.distance(endpoint)
        if self.best_error - error >= 0.1:
            self.best_error = error
            self.deadline = max(self.deadline, now + 2.0)

        target = endpoint if at_end else self._segment(self.index, now - self.segment_start)
        # Scale all axes together before the driver would clip them independently.
        # A model degree of gripper travel is less than one percentage point.
        limit = backend.max_relative_target
        if limit is not None:
            step = actual.distance(target)
            if step > limit:
                backend.move(actual.interpolate(target, limit / step))
                return False
        backend.move(target)
        if not at_end:
            return False
        measured = backend.read()
        if measured.distance(endpoint) > 1.0:
            return False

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
