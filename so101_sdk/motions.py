"""Gesture definitions in the new-calibration URDF's coordinates."""

from dataclasses import dataclass, fields, replace
from math import atan, degrees, isfinite, radians, tan


@dataclass(frozen=True)
class Pose:
    """Six joint angles in the SO-101 model coordinate frame."""

    shoulder_pan: float = 0
    # Raise the forearm, then compensate at the wrist to keep the center gaze level.
    shoulder_lift: float = -33
    elbow_flex: float = 4
    wrist_flex: float = 29
    wrist_roll: float = 0
    gripper: float = 14  # URDF degrees, not LeRobot's normalized opening.

    def blend(self, other: "Pose", t: float) -> "Pose":
        """Interpolate with zero velocity at both ends."""
        return self.interpolate(other, t * t * (3 - 2 * t))

    def distance(self, other: "Pose") -> float:
        """Largest joint error in model degrees."""
        return max(abs(getattr(self, key) - getattr(other, key)) for key in JOINTS)

    def interpolate(self, other: "Pose", u: float) -> "Pose":
        """Advance every joint by the same fraction of the remaining travel."""
        return Pose(*(getattr(self, k) + u * (getattr(other, k) - getattr(self, k)) for k in JOINTS))

    def offset(self, pan: float, lift: float, elbow: float, flex: float, roll: float) -> "Pose":
        """Move relative to the current posture without changing the jaw opening."""
        return Pose(
            self.shoulder_pan + pan, self.shoulder_lift + lift, self.elbow_flex + elbow,
            self.wrist_flex + flex, self.wrist_roll + roll, self.gripper,
        )


JOINTS = tuple(field.name for field in fields(Pose))
NEUTRAL = Pose()
STAND = Pose(0, -20, -30, 35, 0, 14)
DROOP = Pose(-10, -54, 50, 74, 34, 7)
GESTURES = ("neutral", "stand", "droop", "nod", "curious", "shy", "excited", "spin", "sway")
IMAGE_MOTIONS = ("look_at", "greet_image")


def number(args: dict, name: str, low: float, high: float) -> float:
    """Validate a finite numeric argument against inclusive bounds."""
    value = args.get(name)
    if type(value) not in (float, int) or not isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {name}")
    return value


def target(args: dict) -> Pose:
    """Approximate a gaze pose from a normalized point in a centered webcam."""
    # Approximate attention only. Assume a centered webcam with a 70 degree horizontal FOV.
    x, y = (number(args, key, 0, 1) for key in ("x", "y"))
    aspect = number(args, "aspect", 0, float("inf"))
    if not aspect:
        raise ValueError("Expected a positive aspect")
    half = tan(radians(35))
    yaw = degrees(atan((2 * x - 1) * half))
    pitch = degrees(atan((2 * y - 1) * half / aspect))
    return NEUTRAL.offset(yaw, 0, 0, max(-32, min(32, pitch)), 0)


def _idle_shift(start: Pose, duration: float) -> list[tuple[float, Pose]]:
    """Sway into a glance, bob twice, look across, stretch and settle."""
    # Keep the two taps brisk even when the scheduler allows a longer look around.
    tap = min(0.25, duration / 20)
    beat = (duration - 4 * tap) / 16
    glance = start.offset(17, 2, 1, 3, -10)
    down = glance.offset(0, 1, 3, 4, 0)
    across = start.offset(-16, -3, -4, -1, 9)
    path = [
        (3 * beat, glance), (beat, glance),
        (tap, down), (tap, glance), (tap, down), (tap, glance),
        (2 * beat, start.offset(0, -4, 1, 1, -5)),
        (2 * beat, across), (beat, across),
        (3 * beat, start.offset(-6, 6, -14, 3, 19)),
        (4 * beat, start),
    ]
    # The controller requests 5–10 s. Scale travel down for shorter direct SDK calls.
    if duration < 5:
        return [(seconds, start.blend(pose, duration / 5)) for seconds, pose in path]
    return path


def frames(name: str, start: Pose, args: dict) -> list[tuple[float, Pose]]:
    """Return segment durations and target poses relative to the starting posture."""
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
        # Hold the face bearing through both snaps and bow a little on each closure.
        ready = replace(face.offset(0, 5, -5, 0, -12), gripper=31)
        snap = replace(face.offset(0, 6, -2, 5, -6), gripper=5)
        return [
            (0.50, face), (0.16, ready), (0.16, snap),
            (0.19, replace(ready, wrist_roll=9)), (0.16, replace(snap, wrist_roll=5)),
            (0.18, face), (0.52, NEUTRAL),
        ]
    if name == "idle_shift":
        return _idle_shift(start, number(args, "duration_s", 1, 30))
    if name == "spin":
        # Turn base and wrist together around fixed endpoints, even after cancellation.
        left = replace(start, shoulder_pan=54, wrist_roll=90)
        right = replace(start, shoulder_pan=-54, wrist_roll=-90)

        def transition(pose: Pose) -> float:
            return max(
                0.3,
                abs(pose.shoulder_pan - start.shoulder_pan) / 90,
                abs(pose.wrist_roll - start.wrist_roll) / 150,
            )

        return [(transition(left), left), (1.2, right), (transition(right), start)] * 3
    if name == "nod":
        return [
            (0.10, start.offset(0, -1, -2, -2, 0)),
            (0.22, start.offset(0, 2, 5, 9, -3)),
            (0.28, start),
        ]
    if name == "sway":
        return [
            (0.5, start.offset(14, 5, -12, 3, -18)),
            (0.5, start.offset(0, -2, 6, 2, 0)),
            (0.5, start.offset(-14, 5, -12, 3, 18)),
            (0.5, start),
        ]
    if name == "curious":
        glance = Pose(20, -30, 19, 5, -18, 12)
        lean = Pose(11, 3, -9, 10, -39, 23)
        return [
            (0.42, glance), (0.24, replace(glance, wrist_roll=-32)),
            (0.56, lean), (0.34, lean), (0.72, start),
        ]
    if name == "excited":
        tuck = Pose(0, -34, 43, 8, 0, 8)
        left = Pose(-15, -19, -13, 21, 22, 32)
        right = Pose(17, -17, -24, 25, -27, 35)
        return [
            (0.36, tuck),
            (0.41, left),
            (0.17, replace(left, wrist_roll=14, gripper=7)),
            (0.18, replace(left, wrist_roll=20, gripper=27)),
            (0.32, Pose(-3, -28, 31, 5, 6, 11)),
            (0.42, right),
            (0.17, replace(right, wrist_roll=-18, gripper=7)),
            (0.18, replace(right, wrist_roll=-25, gripper=31)),
            (0.30, Pose(6, -26, 20, 11, -12, 15)),
            (0.36, Pose(0, -23, -13, 26, 8, 30)),
            (0.52, start),
        ]
    if name == "shy":
        hide = Pose(-42, -47, 54, 25, -34, 5)
        peek = Pose(-12, -40, 35, 3, 23, 12)
        return [
            (0.58, hide), (0.36, hide), (0.49, peek), (0.24, peek),
            (0.28, Pose(-19, -38, 38, 9, 10, 8)), (0.55, start),
        ]
    if name == "droop":
        # Draw the elbow back before letting the wrist hang and roll inward.
        fold = start.blend(DROOP, 0.62)
        wrist = start.blend(DROOP, 0.30)
        return [
            (0.55, replace(fold, wrist_flex=wrist.wrist_flex, wrist_roll=wrist.wrist_roll)),
            (0.78, DROOP),
        ]
    if name == "stand":
        rise = start.blend(STAND, 0.5)
        return [(0.4, replace(rise, wrist_flex=start.blend(STAND, 0.35).wrist_flex)), (0.4, STAND)]
    return [(0.8, NEUTRAL)]
