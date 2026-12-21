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
        self.status = "running"

    def sample(self, now: float) -> tuple[Pose, bool]:
        """Return the interpolated pose and whether the final target is due."""
        elapsed = max(0.0, now - self.since)
        if self.name == "sway":
            elapsed %= self.duration
        elif elapsed >= self.duration:
            return self.path[-1][1], True
        before = self.start
        for i, (seconds, after) in enumerate(self.path):
            if elapsed < seconds:
                # Cubic Hermite interpolation, with slopes in degrees per second.
                t = elapsed / seconds
                u = t * t * (3 - 2 * t)
                pose = Pose(*(
                    getattr(before, key) + (getattr(after, key) - getattr(before, key)) * u
                    + seconds * t * (1 - t) * ((1 - t) * v0 - t * v1)
                    for key, v0, v1 in zip(JOINTS, self.tangents[i], self.tangents[i + 1], strict=True)
                ))
                return pose, False
            before = after
            elapsed -= seconds
        return before, False

    def poll(self) -> dict:
        """Advance only this handle and report completion after feedback."""
        with self.arm.lock:
            if self.arm.active is self:
                self.arm._advance()
            result: dict[str, Any] = {"status": self.status}
            if self.status == "completed":
                result["result"] = {"action": self.name, "duration_s": self.duration}
            return result

    def cancel(self) -> None:
        """Hold the current pose without disturbing a newer motion."""
        with self.arm.lock:
            if self.arm.active is self:
                self.arm.stop()
