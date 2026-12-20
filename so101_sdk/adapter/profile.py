"""Resolve device settings locally. Discovery never opens a serial or laptop device."""

import re
from functools import partial
from pathlib import Path

import yaml

from ..arm import Arm
from ..backends import JointRange
from ..backends.hardware import open_hardware, validate_hardware
from ..laptop import Camera, Laptop, Microphone, Speaker
from .arm import ArmProvider
from .laptop import LaptopProvider

PROFILES = Path(__file__).parent / "profiles"


def _read(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError(f"Expected a mapping of device or joint settings in {path}")
    return data


def _arm(options: dict, folder: Path, port: int | None) -> ArmProvider:
    if options == {"type": "simulated"}:
        return ArmProvider(Arm(), port)
    if options.get("type") != "lerobot":
        raise ValueError("Expected type: simulated alone or a configured lerobot arm")
    if options.keys() != {"type", "port", "robot_id", "calibration", "max_relative_target"}:
        raise ValueError("A lerobot arm needs port, robot_id, calibration and max_relative_target")
    filename = options["calibration"]
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Expected a joint calibration file path")
    try:
        ranges = {name: JointRange(**axis) for name, axis in _read(folder / filename).items()}
    except TypeError as exc:
        raise ValueError("Each joint needs low_deg, high_deg, at_low and at_high") from exc
    settings = {
        "port": options["port"],
        "robot_id": options["robot_id"],
        "max_relative_target": options["max_relative_target"],
        "ranges": ranges,
    }
    validate_hardware(**settings)
    return ArmProvider(partial(open_hardware, **settings))


def _rate(options: dict) -> int:
    rate = options.get("sample_rate")
    if options.keys() != {"sample_rate"} or type(rate) is not int or rate <= 0:
        raise ValueError("Expected a positive integer sample_rate")
    return rate


def load_profile(profile: str, *, viewer_port: int | None = None) -> list:
    """Build providers without importing LeRobot or opening the viewer."""
    if not re.fullmatch(r"so101/[a-zA-Z0-9_-]+", profile):
        raise ValueError("Expected so101/<profile>")
    path = PROFILES / f"{profile}.yaml"
    config = _read(path)
    if config.keys() != {"arm", "camera", "microphone", "speaker"}:
        raise ValueError("Expected arm, camera, microphone and speaker settings")
    camera = config["camera"]
    device = camera.get("device")
    if camera.get("type") != "webcam" or camera.keys() - {"type", "device"}:
        raise ValueError("Expected a webcam with an optional device index")
    if device is not None and (type(device) is not int or device < 0):
        raise ValueError("Expected a nonnegative webcam index")
    laptop = Laptop(
        camera=Camera(device=device),
        microphone=Microphone(sample_rate=_rate(config["microphone"])),
        speaker=Speaker(sample_rate=_rate(config["speaker"])),
    )
    return [_arm(config["arm"], path.parent, viewer_port), LaptopProvider(laptop)]
