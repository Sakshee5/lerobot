"""Check the installed LeRobot driver with a fake serial bus and no physical devices."""

import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from follower_bus import registers

from so101_sdk.backends.hardware import open_hardware
from so101_sdk.motions import JOINTS


@unittest.skipUnless(find_spec("lerobot"), "Requires the optional LeRobot hardware dependency")
class FollowerTests(unittest.TestCase):
    """Verify the installed SO101Follower against an in-memory bus."""

    def test_real_follower_with_mock_serial_bus(self) -> None:
        """Exercise configuration, measured playback and torque release."""
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        def calibrated(config: SO101FollowerConfig) -> SO101Follower:
            nonlocal state
            config.calibration_dir = Path(folder)
            robot = SO101Follower(config)
            # Use the real bus for unit conversions only. Replace it before connect.
            state = registers(bus, robot.bus)
            robot.bus = bus
            state["Present_Position"].update(shoulder_pan=2200, elbow_flex=3400, wrist_roll=1900)
            return robot

        with (
            TemporaryDirectory() as folder,
            patch("lerobot.robots.so_follower.SO101Follower", side_effect=calibrated),
            patch("so101_sdk.backends.parking.time") as timer,
        ):
            bus = Mock(is_connected=False, is_calibrated=True)
            bus.connect.side_effect = lambda: setattr(bus, "is_connected", True)
            bus.disconnect.side_effect = lambda disable_torque: setattr(bus, "is_connected", False)
            calibration = {
                name: dict(id=i, drive_mode=0, homing_offset=0, range_min=500, range_max=3500)
                for i, name in enumerate(JOINTS, 1)
            }
            (Path(folder) / "mock-sdk-test.json").write_text(json.dumps(calibration))
            now = 0.0

            def advance(seconds: float) -> None:
                nonlocal now
                now += seconds

            timer.monotonic.side_effect = lambda: now
            timer.sleep.side_effect = advance
            state: dict
            park = dict(zip(JOINTS, (2000, 1250, 3000, 2150, 2000, 600), strict=True))
            output = Path(folder) / "measurements.jsonl"
            with open_hardware(
                port="mock-port", robot_id="mock-sdk-test", park_ticks=park, measurements=output,
            ) as arm:
                arm.clock = lambda: now
                self.assertTrue(arm.latest_state()[1]["is_neutral"])
                self.assertIsNone(arm.backend.follower.config.max_relative_target)
                for name in ("nod", "spin", "excited"):
                    motion = arm.start(name)
                    visited = []
                    for _ in range(400):
                        advance(0.02)
                        status = motion.poll()["status"]
                        if motion.index > len(visited):
                            visited.append(arm.backend.read())
                        if status == "completed":
                            break
                    self.assertEqual(status, "completed")
                    self.assertAlmostEqual(motion.elapsed, motion.duration, delta=0.020001)
                    for actual, (_, target) in zip(visited, motion.path, strict=True):
                        self.assertLessEqual(actual.distance(target), 1)
                    self.assertTrue(arm.latest_state()[1]["is_neutral"])
                    bus.disable_torque.assert_not_called()
            events = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([e["name"] for e in events if e["event"] == "end"], [
                "startup_neutral", "nod", "spin", "excited", "shutdown_droop_1", "shutdown_droop_2", "shutdown_park",
            ])
            self.assertEqual(sum(e["event"] == "write" for e in events), bus.sync_write.call_count - 1)
            for key in JOINTS:
                self.assertLessEqual(abs(state["Present_Position"][key] - park[key]), 1)
            bus.disable_torque.assert_called_once()
            bus.disconnect.assert_called_once_with(False)
