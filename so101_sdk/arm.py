"""Expressive SO-101 arm API shared by simulation and calibrated followers."""

from collections.abc import Callable
from dataclasses import asdict
from threading import RLock
from time import monotonic

from .backends import Backend
from .backends.simulation import Simulation
from .motions import WristAim
from .playback import KeyframeMiss, Playback, TrackedPlayback, WristLook


class Arm:
    """Run one expressive motion at a time."""

    def __init__(self, clock: Callable[[], float] = monotonic, *, backend: Backend | None = None):
        """Use simulation unless a follower backend is supplied."""
        self.clock = clock
        self.backend = Simulation() if backend is None else backend
        self.simulated = self.backend.simulated
        self.lock = RLock()
        self.active: Playback | None = None
        self.resting = False
        self._fault = False

    @property
    def faulted(self) -> bool:
        """A hardware fault or an unconfirmed stop requires manual recovery."""
        return self._fault

    def set_rest(self, enabled: bool) -> None:
        """Stop active playback on entry and restrict motion to rest transitions."""
        with self.lock:
            if enabled:
                self.stop()
            self.resting = enabled

    def _finish(self, motion: Playback, status: str, error: Exception | None = None) -> None:
        self.active = None
        motion.status = status
        if self.backend.measurements:
            self.backend.measurements.end(status, error)

    def check_gesture_health(self) -> None:
        """Block further motions if feedback checks fail before a new destination."""
        try:
            self.backend.check_gesture_health()
        except Exception:
            self._fault = True
            raise

    def _advance(self) -> None:
        """Advance one sample under the arm lock. Only poll() drives physical motion."""
        motion = self.active
        if motion is None:
            return
        try:
            if motion._advance(self.clock()):
                self._finish(motion, "completed")
        except Exception as exc:
            self._fault = True
            try:
                self.backend.hold()
                if isinstance(exc, KeyframeMiss):
                    self.backend.check_gesture_health(holding=True)
                    self._fault = False
            except Exception as hold_error:
                raise RuntimeError(
                    "Arm motion failed and position hold could not be confirmed"
                ) from hold_error
            finally:
                self._finish(motion, "failed", exc)
            raise

    def start(self, name: str, arguments: dict | None = None, *, wrist: WristAim | None = None) -> Playback:
        """Check all keyframes against the joint ranges before activating playback."""
        with self.lock:
            if self._fault:
                raise RuntimeError("Arm faulted, reopen the session")
            if self.resting and name not in ("droop", "neutral"):
                raise RuntimeError("Arm is resting")
            if self.simulated:
                self._advance()
            if self.active:
                raise RuntimeError("Arm motion is busy")
            if arguments is not None and not isinstance(arguments, dict):
                raise ValueError("Unknown operation or invalid arguments")
            start = self.backend.read()
            playback = Playback if self.simulated else TrackedPlayback
            if wrist and name == "look_at":
                playback = WristLook
            motion = playback(self, name, arguments or {}, start, self.clock(), wrist=wrist)
            # Reject the entire path before issuing the first command.
            for _, pose in motion.path:
                self.backend.action(pose)
            self.check_gesture_health()
            if self.backend.measurements:
                self.backend.measurements.begin(name, None if name == "sway" else motion.duration)
            self.active = motion
            return motion

    def latest_state(self) -> tuple[float, dict]:
        """Read model angles, neutral posture and current motion without driving hardware."""
        with self.lock:
            if self.simulated:
                self._advance()
            pose = self.backend.read()
            return self.clock(), {
                "joints_deg": asdict(pose),
                "is_neutral": self.backend.is_neutral(pose),
                "motion": self.active.name if self.active else None,
            }

    def stop(self) -> None:
        """Cancel the current motion and request a hold at the measured pose."""
        with self.lock:
            if self.simulated:
                self._advance()
            motion = self.active
            if motion:
                try:
                    self.backend.hold()
                    self.backend.check_gesture_health(holding=True)
                except Exception as exc:
                    self._fault = True
                    self._finish(motion, "failed", exc)
                    raise
                self._finish(motion, "cancelled")
