"""Check the installed LeRobot driver with a fake serial bus and no physical devices."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from so101_sdk.backends.hardware import open_hardware
from so101_sdk.backends.simulation import RANGES
from so101_sdk.motions import JOINTS


@unittest.skipUnless(find_spec("lerobot"), "Requires the optional LeRobot hardware dependency")
class FollowerTests(unittest.TestCase):
    """Verify the installed SO101Follower against an in-memory bus."""

    def test_real_follower_with_mock_serial_bus(self) -> None:
        """Exercise configuration, measured playback and torque release."""
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        def calibrated(config: SO101FollowerConfig) -> SO101Follower:
            robot = SO101Follower(config)
            robot.calibration = dict.fromkeys(JOINTS)
            return robot

        with (
            patch("lerobot.robots.so_follower.so_follower.SerialMotorsBus") as make_bus,
            patch("lerobot.robots.so_follower.SO101Follower", side_effect=calibrated),
        ):
            bus = make_bus.return_value
            bus.is_connected = False
            bus.is_calibrated = True
            bus.connect.side_effect = lambda: setattr(bus, "is_connected", True)
            bus.disconnect.side_effect = lambda disable_torque: setattr(bus, "is_connected", False)
            bus.motors = dict.fromkeys(JOINTS)
            positions = {
                "shoulder_pan": 0.0,
                "shoulder_lift": -24.0,
                "elbow_flex": 18.0,
                "wrist_flex": 6.0,
                "wrist_roll": 0.0,
                "gripper": 24 / 1.1,
            }
            bus.sync_read.side_effect = lambda *args, **kwargs: positions.copy()
            bus.sync_write.side_effect = lambda register, action: positions.update(action)

            with open_hardware(
                port="mock-port", robot_id="mock-sdk-test", ranges=RANGES, max_relative_target=2
            ) as arm:
                now = 0.0
                arm.clock = lambda: now
                motion = arm.start("nod")
                for i in range(1, 65):
                    now = i / 100
                    motion.poll()
                self.assertEqual(motion.status, "completed")
                self.assertTrue(arm.latest_state()[1]["is_neutral"])
                self.assertGreater(bus.sync_write.call_count, 40)
            bus.disconnect.assert_called_once_with(True)
