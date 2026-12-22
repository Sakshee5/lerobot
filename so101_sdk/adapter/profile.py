"""Resolve device settings locally. Discovery never opens a serial or laptop device."""

import re
from functools import partial
from pathlib import Path

import yaml

from ..arm import Arm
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
        raise ValueError(f"Expected a mapping of device settings in {path}")
    return data


def _arm(options: dict, port: int | None, path: Path, measurements: Path | None) -> ArmProvider:
    if options == {"type": "simulated"}:
        if measurements is not None:
            raise ValueError("Measurements require a physical follower")
        return ArmProvider(Arm(), port)
    if options.get("type") != "lerobot":
        raise ValueError("Expected type: simulated alone or a configured lerobot arm")
    if options == {"type": "lerobot", "settings": "local"}:
        path = path.with_suffix(".local.yaml")
        local = _read(path)
        if local.keys() != {"arm"}:
            raise ValueError(f"Expected only arm settings in {path}")
        settings = local["arm"]
    else:
        settings = {key: value for key, value in options.items() if key != "type"}
    if settings.keys() - {"max_relative_target"} != {"port", "robot_id", "park_ticks"}:
        raise ValueError(f"Expected port, robot_id, park_ticks and optional max_relative_target in {path}")
    try:
        validate_hardware(**settings)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return ArmProvider(partial(open_hardware, measurements=measurements, **settings))


def _rate(options: dict) -> int:
    rate = options.get("sample_rate")
    if options.keys() != {"sample_rate"} or type(rate) is not int or rate <= 0:
        raise ValueError("Expected a positive integer sample_rate")
    return rate


def load_profile(profile: str, *, viewer_port: int | None = None, measurements: Path | None = None) -> list:
    """Build providers without importing LeRobot or opening the viewer."""
    if not re.fullmatch(r"so101/[a-zA-Z0-9_-]+", profile):
        raise ValueError("Expected so101/<profile>")
    path = PROFILES / f"{profile}.yaml"
    config = _read(path)
    if config.keys() not in ({"arm"}, {"arm", "camera", "microphone", "speaker"}):
        raise ValueError("Expected arm alone or arm, camera, microphone and speaker settings")
    arm = _arm(config["arm"], viewer_port, path, measurements)
    if "camera" not in config:
        return [arm]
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
    return [arm, LaptopProvider(laptop)]
