"""Check the installed LeRobot driver with a fake serial bus and no physical devices."""

import json
import unittest
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from so101_sdk.backends.hardware import open_hardware
from so101_sdk.motions import JOINTS, NEUTRAL


@unittest.skipUnless(find_spec("lerobot"), "Requires the optional LeRobot hardware dependency")
class FollowerTests(unittest.TestCase):
    """Verify the installed SO101Follower against an in-memory bus."""

    def test_real_follower_with_mock_serial_bus(self) -> None:
        """Exercise configuration, measured playback and torque release."""
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        def calibrated(config: SO101FollowerConfig) -> SO101Follower:
            config.calibration_dir = Path(folder)
            robot = SO101Follower(config)
            robot.bus.motors = make_bus.call_args.kwargs["motors"]
            return robot

        with (
            TemporaryDirectory() as folder,
            patch("lerobot.robots.so_follower.so_follower.SerialMotorsBus") as make_bus,
            patch("lerobot.robots.so_follower.SO101Follower", side_effect=calibrated),
        ):
            bus = make_bus.return_value
            bus.is_connected = False
            bus.is_calibrated = True
            bus.connect.side_effect = lambda: setattr(bus, "is_connected", True)
            bus.disconnect.side_effect = lambda disable_torque: setattr(bus, "is_connected", False)
            calibration = {
                name: dict(id=i, drive_mode=0, homing_offset=0, range_min=500, range_max=3500)
                for i, name in enumerate(JOINTS, 1)
            }
            (Path(folder) / "mock-sdk-test.json").write_text(json.dumps(calibration))
            bus.resolution.return_value = 4096
            positions = asdict(NEUTRAL)
            positions["gripper"] = (NEUTRAL.gripper + 10) * 100 / 110
            bus.sync_read.side_effect = lambda *args, **kwargs: positions.copy()
            bus.sync_write.side_effect = lambda register, action: positions.update(action)

            with open_hardware(port="mock-port", robot_id="mock-sdk-test", max_relative_target=5) as arm:
                now = 0.0
                arm.clock = lambda: now
                motion = arm.start("nod")
                for i in range(1, 65):
                    now = i / 100
                    motion.poll()
                self.assertEqual(motion.status, "completed")
                self.assertTrue(arm.latest_state()[1]["is_neutral"])
                self.assertGreater(bus.sync_write.call_count, 40)
                spin = arm.start("spin")
                for i in range(1, 366):
                    now = 0.64 + i / 50
                    spin.poll()
                    self.assertAlmostEqual(positions["shoulder_pan"], 0.6 * positions["wrist_roll"])
                    if i % 60 == 30:
                        direction = 1 if i % 120 == 30 else -1
                        self.assertAlmostEqual(positions["shoulder_pan"], direction * 54)
                        self.assertAlmostEqual(positions["wrist_roll"], direction * 90)
                self.assertEqual(spin.status, "completed")
                self.assertTrue(arm.latest_state()[1]["is_neutral"])
            bus.disconnect.assert_called_once_with(True)
