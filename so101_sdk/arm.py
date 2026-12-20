"""Time-based joint interpolation in the new-calibration URDF's coordinates."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import atan, degrees, isfinite, radians, tan
from threading import RLock
from time import monotonic
from typing import Any


@dataclass(frozen=True)
class Pose:
    shoulder_pan: float = 0
    shoulder_lift: float = -24
    elbow_flex: float = 18
    wrist_flex: float = 6
    wrist_roll: float = 0
    gripper: float = 14  # URDF degrees, not LeRobot's normalized opening.

    def blend(self, other: "Pose", t: float) -> "Pose":
        u = t * t * (3 - 2 * t)
        return Pose(**{k: a + u * (getattr(other, k) - a) for k, a in asdict(self).items()})


NEUTRAL = Pose()
GESTURES = ("neutral", "stand", "droop", "nod", "curious", "shy", "excited", "sway")
IMAGE_MOTIONS = ("look_at", "greet_image")


def number(args: dict, name: str, low: float, high: float) -> float:
    value = args.get(name)
    if type(value) not in (float, int) or not isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {name}")
    return value


def target(args: dict) -> Pose:
    # Approximate attention only. Assume a centered webcam with a 70 degree horizontal FOV.
    x, y = (number(args, key, 0, 1) for key in ("x", "y"))
    aspect = number(args, "aspect", 0, float("inf"))
    if not aspect:
        raise ValueError("Expected a positive aspect")
    half = tan(radians(35))
    yaw = degrees(atan((2 * x - 1) * half))
    pitch = degrees(atan((2 * y - 1) * half / aspect))
    return replace(NEUTRAL, shoulder_pan=yaw, wrist_flex=6 + max(-32, min(32, pitch)))


def frames(name: str, start: Pose, args: dict) -> list[tuple[float, Pose]]:
    if name in GESTURES:
        fields = set()
    elif name in IMAGE_MOTIONS:
        fields = {"x", "y", "aspect"}
    elif name == "idle_shift":
        fields = {"duration_s"}
        if not args:
            args = {"duration_s": 5}
    else:
        raise ValueError(f"Unknown motion {name}")
    if args.keys() != fields:
        raise ValueError(f"Invalid arguments for {name}")
    if name == "look_at":
        return [(0.32, target(args))]
    if name == "greet_image":
        face = target(args)
        nod = replace(face, wrist_flex=face.wrist_flex + 13, gripper=24)
        return [(0.56, face), (0.22, face), (0.22, nod), (0.27, face), (0.55, NEUTRAL)]
    if name == "idle_shift":
        duration = number(args, "duration_s", 1, 30)
        return [(duration * 0.4, replace(start, shoulder_pan=min(55, start.shoulder_pan + 5),
                                         wrist_roll=max(-45, start.wrist_roll - 8))), (duration * 0.6, start)]
    if name == "nod":
        return [(0.24, replace(start, wrist_flex=min(start.wrist_flex + 16, 66))), (0.32, start)]
    if name == "sway":
        return [(0.5, replace(start, shoulder_pan=max(-65, min(65, start.shoulder_pan + offset))))
                for offset in (9, 0, -9, 0)]
    if name == "curious":
        glance = Pose(17, -24, 16, 2, -24)
        lean = Pose(12, 2, -7, 9, -24, 20)
        return [(0.45, glance), (0.3, glance), (0.55, lean), (0.38, lean), (0.66, start)]
    if name == "excited":
        tuck = Pose(0, -30, 42, 12)
        return [(0.32, tuck), (0.38, Pose(-14, -22, -19, 26, 13, 32)),
                (0.32, tuck), (0.38, Pose(14, -22, -19, 26, -13, 32)), (0.52, start)]
    if name == "shy":
        away = Pose(-42, -42, 53, 10, -16, 4)
        return [(0.6, away), (0.4, away), (0.42, Pose(-14, -34, 32, 4, 18)), (0.55, start)]
    return [(0.8, {"neutral": NEUTRAL, "stand": Pose(0, -20, -30, 35),
                   "droop": Pose(0, 6, 12, 15)}[name])]


class Playback:
    def __init__(self, arm: "Arm", name: str, args: dict, now: float):
        self.arm = arm
        self.name = name
        self.start = arm.pose
        self.since = now
        self.path = frames(name, self.start, args)
        self.duration = sum(seconds for seconds, _ in self.path)
        self.status = "running"

    def sample(self, now: float) -> Pose:
        elapsed = max(0.0, now - self.since)
        if self.name == "sway":
            elapsed %= self.duration
        elif elapsed >= self.duration:
            self.status = "completed"
            return self.path[-1][1]
        before = self.start
        for seconds, after in self.path:
            if elapsed < seconds:
                return before.blend(after, elapsed / seconds)
            before = after
            elapsed -= seconds
        return before

    def poll(self) -> dict:
        with self.arm.lock:
            self.arm.update()
            result: dict[str, Any] = {"status": self.status}
            if self.status == "completed":
                result["result"] = {"action": self.name, "duration_s": self.duration}
            return result

    def cancel(self) -> None:
        with self.arm.lock:
            self.arm.update()
            if self.arm.active is self:
                self.status = "cancelled"
                self.arm.active = None


class Arm:
    def __init__(self, clock: Callable[[], float] = monotonic):
        self.clock = clock
        self.pose = NEUTRAL
        self.lock = RLock()
        self.active: Playback | None = None
        self.resting = False

    def set_rest(self, enabled: bool) -> None:
        with self.lock:
            if enabled:
                self.stop()
            self.resting = enabled

    def update(self) -> float:
        now = self.clock()
        if self.active:
            self.pose = self.active.sample(now)
            if self.active.status == "completed":
                self.active = None
        return now

    def start(self, name: str, arguments: dict | None = None) -> Playback:
        with self.lock:
            if self.resting and name not in ("droop", "neutral"):
                raise RuntimeError("Arm is resting")
            now = self.update()
            if self.active:
                raise RuntimeError("Arm motion is busy")
            if arguments is not None and not isinstance(arguments, dict):
                raise ValueError("Unknown operation or invalid arguments")
            self.active = Playback(self, name, arguments or {}, now)
            return self.active

    def latest_state(self) -> tuple[float, dict]:
        with self.lock:
            now = self.update()
            return now, {"joints_deg": asdict(self.pose), "is_neutral": self.pose == NEUTRAL,
                         "motion": self.active.name if self.active else None}

    def stop(self) -> None:
        with self.lock:
            if self.active:
                self.active.cancel()
