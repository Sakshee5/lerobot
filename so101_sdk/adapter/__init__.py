"""Discover SO-101 providers without opening devices or starting the viewer."""

import re

from .arm import ArmProvider
from .laptop import LaptopProvider
from .profile import PROFILES, load_profile

__all__ = ["ArmProvider", "LaptopProvider", "connect", "load_profile"]


def connect(robot_id: str, port: int | None, *, config: str) -> list:
    """Resolve the SDK deployment matching the controller profile name."""
    if robot_id != "so101" or not re.fullmatch(r"[a-zA-Z0-9_-]+", config or ""):
        raise ValueError("Expected so101/<profile>")
    return load_profile(PROFILES / robot_id / f"{config}.yaml", port)
