"""Resolve device settings locally. Discovery never opens a serial or laptop device."""

import re
from functools import partial
from pathlib import Path

import yaml

from ..arm import Arm
from ..backends.hardware import open_hardware, validate_hardware
from ..backends.simulation import Simulation
from ..laptop import Camera, Laptop, Microphone, Speaker
from ..motions import NEUTRAL, WristAim
from .arm import ArmProvider
from .laptop import LaptopProvider
from .wrist import WristProvider

PROFILES = Path(__file__).parent / "profiles"


def _read(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError(f"Expected a mapping of device settings in {path}")
    return data


def _arm(
    options: dict, port: int | None, path: Path, measurements: Path | None, wrist: WristAim | None = None
) -> ArmProvider:
    neutral = wrist.neutral if wrist else NEUTRAL
    if options == {"type": "simulated"}:
        if measurements is not None:
            raise ValueError("Measurements require a physical follower")
        return ArmProvider(Arm(backend=Simulation(neutral)), port, wrist=wrist)
    if options.get("type") != "lerobot":
        raise ValueError("Expected type: simulated alone or a configured lerobot arm")
    if set(options) == {"type", "settings"} and options["settings"] in ("local", "robot-base"):
        source = path.stem if options["settings"] == "local" else options["settings"]
        path = path.with_name(f"{source}.local.yaml")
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
    hardware = partial(open_hardware, measurements=measurements, neutral=neutral, **settings)
    return ArmProvider(hardware, wrist=wrist)


def _wrist(path: Path, options: dict) -> tuple[WristProvider, WristAim]:
    if options != {"type": "wrist", "settings": "local"}:
        raise ValueError("Expected a wrist camera with local settings")
    local = path.with_suffix(".local.yaml")
    data = _read(local)
    if data.keys() != {"camera"}:
        raise ValueError(f"Expected only camera settings in {local}")
    camera = data["camera"]
    device = camera.pop("device", None)
    index = type(device) is int and device >= 0
    v4l = isinstance(device, str) and re.fullmatch(r"/dev/(video[0-9]+|v4l/by-(id|path)/[^/]+)", device)
    if not (index or v4l):
        raise ValueError(f"Specify a camera device index or V4L path in {local}")
    resolution = camera.pop("resolution", None)
    if resolution is not None:
        if (not isinstance(resolution, list) or len(resolution) != 2
                or not all(type(v) is int and v > 0 for v in resolution)
                or resolution[0] * resolution[1] * 3 > 32 * 1024 * 1024):
            raise ValueError(f"Expected a supported [width, height] in {local}")
        resolution = tuple(resolution)
    try:
        aim = WristAim(**camera)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{local}: {exc}") from exc
    return WristProvider(Camera(device=device, recover=True, resolution=resolution)), aim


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
    if config.keys() == {"arm", "camera"}:
        wrist, aim = _wrist(path, config["camera"])
        return [_arm(config["arm"], viewer_port, path, measurements, aim), wrist]
    if config.keys() not in ({"arm"}, {"arm", "camera", "microphone", "speaker"}):
        raise ValueError("Expected arm alone, arm and wrist camera, or arm with laptop devices")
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
