"""Exercise the public LeRobot boundary without importing drivers or opening a port."""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider, load_profile
from so101_sdk.backends.hardware import open_hardware
from so101_sdk.motions import JOINTS, NEUTRAL


class HardwareTests(unittest.TestCase):
    """Exercise physical session lifecycle and motion failures with a fake follower."""

    def setUp(self) -> None:
        """Model LeRobot degree feedback and normalized jaw opening."""
        self.now = 0.0
        self.options = {
            "port": "mock-port",
            "robot_id": "fixture",
            "max_relative_target": 2,
        }
        self.robot = Mock(is_connected=True, is_calibrated=True)
        self.robot.bus.motors = {
            name: SimpleNamespace(id=i, model="sts3215") for i, name in enumerate(JOINTS, 1)
        }
        self.robot.bus.resolution.return_value = 4096
        self.robot.calibration = {
            name: SimpleNamespace(id=i, range_min=500, range_max=3500) for i, name in enumerate(JOINTS, 1)
        }
        self.position = {f"{name}.pos": value for name, value in asdict(NEUTRAL).items()}
        self.position["gripper.pos"] = (NEUTRAL.gripper + 10) * 100 / 110
        self.robot.get_observation.side_effect = self.position.copy
        self.robot.send_action.side_effect = self.apply_action
        self.driver = ModuleType("lerobot.robots.so_follower")
        self.driver.SO101FollowerConfig = Mock()
        self.driver.SO101Follower = Mock(return_value=self.robot)
        modules = patch.dict(sys.modules, {self.driver.__name__: self.driver})
        modules.start()
        self.addCleanup(modules.stop)

    def apply_action(self, action: dict) -> dict:
        """Apply an unclipped command immediately."""
        self.position.update(action)
        return action

    def test_discovery_and_default_arm_never_construct_a_driver(self) -> None:
        """Keep simulation independent of the optional hardware environment."""
        provider, _ = load_profile("so101/laptop")
        with provider.open() as session:
            session.start("curious", {}).poll()
        self.driver.SO101Follower.assert_not_called()

    def _deployment(self) -> tuple[Path, dict]:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name) / "so101"
        folder.mkdir()
        return folder / "laptop.yaml", {
            "arm": {
                "type": "lerobot",
                "port": "mock-port",
                "robot_id": "fixture",
                "max_relative_target": 2,
            },
            "camera": {"type": "webcam", "device": 1},
            "microphone": {"sample_rate": 24000},
            "speaker": {"sample_rate": 48000},
        }

    def test_switch_backend_only_in_adapter_profile(self) -> None:
        """Select physical execution without touching the controller or opening devices at discovery."""
        path, config = self._deployment()
        with patch("so101_sdk.adapter.profile.PROFILES", path.parent.parent):
            path.write_text(yaml.safe_dump({**config, "arm": {"type": "simulated"}}))
            sim, _ = load_profile("so101/laptop", viewer_port=8766)
            path.write_text(yaml.safe_dump(config))
            hardware, laptop = load_profile("so101/laptop", viewer_port=8766)
            self.assertEqual(laptop.laptop.camera.device, 1)
            self.assertEqual(laptop.describe()["streams"]["audio.input"]["sample_rate"], 24000)
            self.assertTrue(sim.describe()["visualizations"])
            self.assertEqual(hardware.describe(), {**sim.describe(), "visualizations": []})
            self.driver.SO101Follower.assert_not_called()
            with hardware.open() as session:
                self.assertFalse(session.arm.simulated)
                self.assertTrue(session.latest("body.posture")[1]["is_neutral"])
                session.start("nod", {}).poll()
                self.robot.send_action.assert_called_once()
            self.robot.disconnect.assert_called_once()

    def test_invalid_profile_never_opens_a_device(self) -> None:
        """Reject unknown modes and legacy calibration overrides without fallback."""
        path, config = self._deployment()
        with patch("so101_sdk.adapter.profile.PROFILES", path.parent.parent):
            for change in (
                {"type": "simulated"},
                {"type": "auto"},
                {"port": None},
                {"max_relative_target": 0},
                {"calibration": "ranges.local.yaml"},
            ):
                path.write_text(yaml.safe_dump({**config, "arm": {**config["arm"], **change}}))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    load_profile("so101/laptop")
            with self.assertRaises(ValueError):
                load_profile("so101/../laptop")
        self.driver.SO101Follower.assert_not_called()

    def test_failed_hardware_open_releases_provider(self) -> None:
        """Allow a fresh session after the driver rejected the first calibration."""
        path, config = self._deployment()
        path.write_text(yaml.safe_dump(config))
        with patch("so101_sdk.adapter.profile.PROFILES", path.parent.parent):
            provider, _ = load_profile("so101/laptop")
        self.robot.is_calibrated = False
        with self.assertRaisesRegex(RuntimeError, "calibration"), provider.open():
            self.fail()
        self.robot.is_calibrated = True
        with provider.open() as session:
            self.assertFalse(session.adopt_rest())
        self.assertEqual(self.robot.disconnect.call_count, 2)

    def test_same_motion_and_model_feedback_with_calibrated_units(self) -> None:
        """Compare the simulated and measured greeting throughout playback."""
        simulated = Arm(lambda: self.now)
        target = {"x": 0.75, "y": 0.4, "aspect": 1.5}
        with open_hardware(**self.options) as arm:
            self.driver.SO101FollowerConfig.assert_called_once_with(
                id="fixture", port="mock-port", use_degrees=True, max_relative_target=2.0
            )
            self.robot.connect.assert_called_once_with(calibrate=False)
            arm.clock = lambda: self.now
            with ArmProvider(arm).open() as session:
                real = session.start("greet_image", target)
                sim = simulated.start("greet_image", target)
                for i in range(20):
                    self.now = i / 10
                    self.assertEqual(real.poll(), sim.poll())
                    joints = session.latest("arm.state")[1]["joints_deg"]
                    expected = simulated.latest_state()[1]["joints_deg"]
                    for name in JOINTS:
                        self.assertAlmostEqual(joints[name], expected[name])
                    self.assertAlmostEqual(self.position["shoulder_pan.pos"], expected["shoulder_pan"])
                    self.assertAlmostEqual(self.position["gripper.pos"], (expected["gripper"] + 10) / 1.1)
                self.assertEqual(real.poll()["status"], "completed")
                self.assertEqual(session.latest("body.posture")[1], {"is_neutral": True})
        self.robot.disconnect.assert_called_once()

    def test_cancel_holds_feedback_and_old_handle_cannot_drive_new_motion(self) -> None:
        """Verify cancellation uses fresh feedback and stale handles stay inert."""
        self.position["shoulder_pan.pos"] = 16
        with open_hardware(**self.options) as arm:
            arm.clock = lambda: self.now
            motion = arm.start("stand")
            self.assertAlmostEqual(motion.start.shoulder_pan, 16)
            self.now = 0.4
            arm.latest_state()
            self.robot.send_action.assert_not_called()
            self.position["shoulder_pan.pos"] = 12
            motion.cancel()
            self.robot.send_action.assert_called_once_with(self.position)
            arm.start("neutral")
            motion.poll()
            motion.cancel()
            self.assertEqual(self.robot.send_action.call_count, 1)
        self.assertEqual(self.robot.send_action.call_count, 2)
        self.robot.disconnect.assert_called_once()

    def test_clipped_target_needs_measured_feedback(self) -> None:
        """Ignore command acknowledgements until the measured pose converges."""
        self.robot.send_action.side_effect = lambda action: dict(self.position)
        with open_hardware(**self.options) as arm:
            arm.clock = lambda: self.now
            motion = arm.start("stand")
            self.now = 0.9
            self.assertEqual(motion.poll()["status"], "running")
            self.position.update(self.robot.send_action.call_args.args[0])
            self.assertEqual(motion.poll()["status"], "completed")

    def test_stalled_follower_times_out_and_blocks_further_motion(self) -> None:
        """Require a new hardware session after the settling deadline."""
        self.robot.send_action.side_effect = lambda action: action
        with open_hardware(**self.options) as arm:
            arm.clock = lambda: self.now
            motion = arm.start("stand")
            self.now = 0.9
            self.assertEqual(motion.poll()["status"], "running")
            self.now = 3
            with self.assertRaises(TimeoutError):
                motion.poll()
            self.robot.send_action.assert_called_with(self.position)
            with self.assertRaisesRegex(RuntimeError, "faulted"):
                arm.start("stand")
        self.robot.disconnect.assert_called_once()

    def test_missing_calibration_never_connects(self) -> None:
        """Reject a missing calibration before opening a serial port."""
        self.robot.calibration = {}
        with self.assertRaisesRegex(RuntimeError, "calibration"), open_hardware(**self.options):
            self.fail()
        self.robot.connect.assert_not_called()

    def test_mismatched_calibration_disconnects_without_motion(self) -> None:
        """Release a follower whose calibration does not match the stored profile."""
        self.robot.is_calibrated = False
        with self.assertRaisesRegex(RuntimeError, "calibration"), open_hardware(**self.options):
            self.fail()
        self.robot.send_action.assert_not_called()
        self.robot.disconnect.assert_called_once()

    def test_reject_invalid_config_before_connecting(self) -> None:
        """Validate explicit choices before opening the driver."""
        for key, value in (
            ("port", ""),
            ("robot_id", ""),
            ("max_relative_target", 0),
            ("max_relative_target", float("nan")),
        ):
            with (
                self.subTest(key=key),
                self.assertRaises(ValueError),
                open_hardware(**{**self.options, key: value}),
            ):
                self.fail()
        self.robot.connect.assert_not_called()

    def test_path_is_validated_before_first_write(self) -> None:
        """Reject an unreachable intermediate pose before starting the gesture."""
        self.robot.calibration["elbow_flex"].range_max = 1000
        with open_hardware(**self.options) as arm, self.assertRaises(ValueError):
            arm.start("excited")
        self.robot.send_action.assert_not_called()

    def test_spin_checks_both_calibrated_axes_before_moving(self) -> None:
        for joint in ("wrist_roll", "shoulder_pan"):
            with self.subTest(joint=joint), patch.object(self.robot.calibration[joint], "range_max", 1500):
                with open_hardware(**self.options) as arm, self.assertRaisesRegex(ValueError, joint):
                    arm.start("spin")
        self.robot.send_action.assert_not_called()

    def test_invalid_calibration_rejected_before_connection(self) -> None:
        for key, value in (("range_min", 3500), ("range_max", 4096), ("id", 7)):
            with self.subTest(key=key), patch.object(self.robot.calibration["gripper"], key, value):
                with self.assertRaisesRegex(RuntimeError, "calibration"), open_hardware(**self.options):
                    self.fail()
        self.robot.connect.assert_not_called()

    def test_driver_uses_its_own_resolution_and_relative_target(self) -> None:
        self.robot.bus.resolution.return_value = 8192
        with open_hardware(**{**self.options, "max_relative_target": 6}) as arm:
            self.assertEqual(self.driver.SO101FollowerConfig.call_args.kwargs["max_relative_target"], 6.0)
            with self.assertRaisesRegex(ValueError, "wrist_roll"):
                arm.start("spin")
        self.robot.send_action.assert_not_called()

    def test_bad_feedback_prevents_motion_and_disconnects(self) -> None:
        """Reject invalid initial feedback and release the connection."""
        self.position["elbow_flex.pos"] = float("nan")
        with self.assertRaises(ValueError), open_hardware(**self.options):
            self.fail()
        self.robot.send_action.assert_not_called()
        self.robot.disconnect.assert_called_once()

    def test_disconnect_even_when_hold_fails(self) -> None:
        """Release the driver even after a failed hold."""
        self.robot.send_action.side_effect = OSError("link down")
        with self.assertRaises(OSError), open_hardware(**self.options) as arm:
            arm.start("stand")
        self.robot.disconnect.assert_called_once()
