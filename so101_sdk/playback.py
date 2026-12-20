"""Shared time-based gesture playback."""

from typing import TYPE_CHECKING, Any

from .motions import Pose, frames

if TYPE_CHECKING:
    from .arm import Arm


class Playback:
    """One cancellable trajectory tied to an arm."""

    def __init__(self, arm: "Arm", name: str, args: dict, start: Pose, now: float):
        """Build the trajectory starting from measured joint angles."""
        self.arm = arm
        self.name = name
        self.start = start
        self.since = now
        self.path = frames(name, start, args)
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
        for seconds, after in self.path:
            if elapsed < seconds:
                return before.blend(after, elapsed / seconds), False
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
