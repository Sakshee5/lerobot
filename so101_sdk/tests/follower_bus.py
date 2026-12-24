"""Serial register fixture shared by hardware and LeRobot integration tests."""

from typing import TYPE_CHECKING
from unittest.mock import Mock

from so101_sdk.motions import JOINTS

if TYPE_CHECKING:
    from lerobot.motors import SerialMotorsBus


def registers(bus: Mock, codec: "SerialMotorsBus | None" = None) -> dict:
    """Model raw register reads separately from normalized position commands."""
    state = {
        "Torque_Enable": dict.fromkeys(JOINTS, 0),
        "Status": dict.fromkeys(JOINTS, 0),
        "Operating_Mode": dict.fromkeys(JOINTS, 0),
        "Present_Position": dict.fromkeys(JOINTS, 1200),
        "Goal_Position": dict.fromkeys(JOINTS, 0),
    }

    def read(name, *, normalize=True, **kwargs):
        if name == "Present_Position" and normalize and codec is not None:
            values = codec._normalize({m.id: state[name][k] for k, m in codec.motors.items()})
            return {k: values[m.id] for k, m in codec.motors.items()}
        return state[name].copy()

    def write(name, values, *, normalize=True, **kwargs):
        if name == "Goal_Position" and normalize and codec is not None:
            raw = codec._unnormalize({m.id: values[k] for k, m in codec.motors.items()})
            values = {k: raw[m.id] for k, m in codec.motors.items()}
            state["Present_Position"] = values.copy()
        state[name] = values.copy()

    def enable():
        if state["Goal_Position"] != state["Present_Position"]:
            raise AssertionError("Stale targets at torque enable")
        state["Torque_Enable"] = dict.fromkeys(JOINTS, 1)

    if codec is not None:
        bus.motors = codec.motors
        bus.resolution.side_effect = codec.resolution
    bus.sync_read.side_effect = read
    bus.sync_write.side_effect = write
    bus.enable_torque.side_effect = enable
    bus.disable_torque.side_effect = lambda **kw: state["Torque_Enable"].update(dict.fromkeys(JOINTS, 0))
    return state
