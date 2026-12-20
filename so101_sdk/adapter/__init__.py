"""Discover SO-101 providers without opening devices or starting the viewer."""

from ..arm import Arm
from ..laptop import Laptop
from .arm import ArmProvider
from .laptop import LaptopProvider

__all__ = ["ArmProvider", "LaptopProvider", "connect"]


def connect(robot_id: str, port: int | None, *, config: str) -> list:
    """Build simulated arm and laptop providers without opening either device."""
    if robot_id != "so101" or config != "laptop":
        raise ValueError("Expected so101/laptop")
    return [ArmProvider(Arm(), port), LaptopProvider(Laptop())]
