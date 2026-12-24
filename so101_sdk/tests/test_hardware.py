"""Exercise the public LeRobot boundary without importing drivers or opening a port."""

import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from follower_bus import registers

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider, load_profile
from so101_sdk.adapter.profile import PROFILES
from so101_sdk.backends.hardware import open_hardware, read_park
from so101_sdk.motions import DROOP, JOINTS, NEUTRAL, STAND, WristAim, frames
from so101_sdk.playback import KeyframeMiss, Playback


class HardwareTests(unittest.TestCase):
    """Exercise physical session lifecycle and motion failures with a fake follower."""

    def setUp(self) -> None:
        """Model LeRobot degree feedback and normalized jaw opening."""
        self.now = 0.0
        self.options = {
            "port": "mock-port",
            "robot_id": "fixture",
            "max_relative_target": 2,
            "park_ticks": dict.fromkeys(JOINTS, 1200),
        }
        self.robot = Mock(is_connected=True, is_calibrated=True)
        self.robot.config.num_read_retries = 2
        self.robot.bus.motors = {
            name: SimpleNamespace(id=i, model="sts3215") for i, name in enumerate(JOINTS, 1)
        }
        self.robot.bus.resolution.return_value = 4096
        self.robot.calibration = {
            name: SimpleNamespace(id=i, drive_mode=0, range_min=500, range_max=3500) for i, name in enumerate(JOINTS, 1)
        }
        self.position = {f"{name}.pos": value for name, value in asdict(NEUTRAL).items()}
        self.position["gripper.pos"] = (NEUTRAL.gripper + 10) * 100 / 110
        self.state = registers(self.robot.bus)
        clock = patch("so101_sdk.backends.parking.time")
        self.timer = clock.start()
        self.addCleanup(clock.stop)
        self.timer.monotonic.side_effect = lambda: self.now
        self.timer.sleep.side_effect = self.advance
        self.robot.get_observation.side_effect = self.position.copy
        self.robot.send_action.side_effect = self.apply_action
        self.driver = ModuleType("lerobot.robots.so_follower")
        self.driver.SO101FollowerConfig = Mock()
        self.driver.SO101Follower = Mock(return_value=self.robot)
        modules = patch.dict(sys.modules, {self.driver.__name__: self.driver})
        modules.start()
        self.addCleanup(modules.stop)

    def advance(self, seconds: float) -> None:
        self.now += seconds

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
                **self.options,
            },
            "camera": {"type": "webcam", "device": 1},
            "microphone": {"sample_rate": 24000},
            "speaker": {"sample_rate": 48000},
        }

    def _robot_profile(self) -> Path:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        path = root / "so101/robot-base.yaml"
        path.parent.mkdir()
        path.write_bytes((PROFILES / "so101/robot-base.yaml").read_bytes())
        profiles = patch("so101_sdk.adapter.profile.PROFILES", root)
        profiles.start()
        self.addCleanup(profiles.stop)
        return path.with_suffix(".local.yaml")

    def test_robot_profile_uses_local_settings_only_on_the_arm(self) -> None:
        """Discovery publishes no laptop devices or local settings and sends no commands."""
        self._robot_profile().write_text(yaml.safe_dump({"arm": self.options}))
        provider, = load_profile("so101/robot-base", viewer_port=8766)
        self.assertEqual(provider.describe(), {**ArmProvider(Arm()).describe(), "close_timeout_s": 90})
        self.driver.SO101Follower.assert_not_called()
        with provider.open() as session:
            self.assertFalse(session.arm.simulated)
            self.driver.SO101FollowerConfig.assert_called_once_with(
                id="fixture", port="mock-port", use_degrees=True, max_relative_target=2.0,
                disable_torque_on_disconnect=False,
            )
            self.robot.send_action.assert_not_called()

    def test_measurements_capture_lifecycle_and_lag_without_extra_bus_calls(self) -> None:
        local = self._robot_profile()
        options = {**self.options, "max_relative_target": None}
        local.write_text(yaml.safe_dump({"arm": options}))
        output = local.with_suffix(".jsonl")
        provider, = load_profile("so101/robot-base", measurements=output)
        self.assertFalse(output.exists())
        with patch("so101_sdk.measurements.monotonic", side_effect=lambda: self.now), provider.open() as session:
            self.position["shoulder_pan.pos"] = 3
            motion = session.start("neutral", {})
            self.robot.get_observation.reset_mock()
            self.robot.send_action.side_effect = lambda goal: goal
            for _ in range(40):
                self.assertEqual(self._poll(motion)["status"], "running")
            self.robot.send_action.side_effect = self.apply_action
            self.assertEqual(self._poll(motion)["status"], "completed")
            self.assertEqual(self.robot.send_action.call_count, 41)
            self.assertEqual(self.robot.get_observation.call_count, 43)
            session.start("spin", {}).cancel()
        events = [json.loads(line) for line in output.read_text().splitlines()]
        ends = [e for e in events if e["event"] == "end"]
        self.assertEqual([e["name"] for e in ends], [
            "startup_neutral", "neutral", "spin", "shutdown_droop_1", "shutdown_droop_2", "shutdown_park",
        ])
        self.assertEqual(ends[2]["status"], "cancelled")
        summary = ends[1]
        self.assertEqual(summary["commands"], 41)
        self.assertEqual(summary["reads"], 43)
        self.assertAlmostEqual(summary["command_hz"], 50)
        self.assertAlmostEqual(summary["max_command_gap_ms"], 20)
        self.assertAlmostEqual(summary["actual_s"], 0.82)
        self.assertEqual(summary["planned_s"], 0.8)
        self.assertEqual(summary["peak_error_deg"]["shoulder_pan"], 3)
        frame = [e for e in events if e["event"] == "keyframe"][1]
        self.assertAlmostEqual(frame["wait_s"], 0.02)
        self.assertEqual(frame["measured_deg"], frame["target_deg"])
        self.robot.bus.disable_torque.assert_called_once()

    def test_trace_failure_does_not_interrupt_parking(self) -> None:
        with TemporaryDirectory() as folder, self.assertLogs("so101_sdk.measurements", level="ERROR"):
            with open_hardware(**self.options, measurements=Path(folder) / "arm.jsonl") as arm:
                arm.backend.measurements.stream.close()
                arm.start("nod").cancel()
        self.robot.bus.disable_torque.assert_called_once()

    def test_incomplete_driver_report_only_disables_measurements(self) -> None:
        def apply_without_report(action: dict) -> dict:
            self.apply_action(action)
            return {}

        self.robot.send_action.side_effect = apply_without_report
        with TemporaryDirectory() as folder, self.assertLogs("so101_sdk.measurements", level="ERROR"):
            with open_hardware(**self.options, measurements=Path(folder) / "arm.jsonl") as arm:
                arm.start("nod").cancel()
                self.assertFalse(arm.backend.measurements.enabled)
        self.robot.bus.disable_torque.assert_called_once()

    def test_invalid_trace_destination_never_opens_driver(self) -> None:
        with TemporaryDirectory() as folder, self.assertRaises(OSError), open_hardware(
            **self.options, measurements=Path(folder) / "missing" / "arm.jsonl",
        ):
            self.fail()
        self.driver.SO101Follower.assert_not_called()

    def test_local_profile_defaults_to_uncapped_simulator_timing(self) -> None:
        local = self._robot_profile()
        options = self.options.copy()
        del options["max_relative_target"]
        local.write_text(yaml.safe_dump({"arm": options}))
        provider, = load_profile("so101/robot-base")
        with provider.open() as session:
            self.assertIsNone(self.driver.SO101FollowerConfig.call_args.kwargs["max_relative_target"])
            self.assertIsNone(session.arm.backend.max_relative_target)
            for name in ("nod", "shy", "curious", "excited", "spin", "stand", "droop", "neutral"):
                with self.subTest(name=name):
                    motion = session.start(name, {})
                    # Deliberately poll off the keyframe boundaries.
                    self.finish(motion, interval=0.037)
                    self.assertAlmostEqual(motion.elapsed, motion.duration, delta=0.037)
                    self.assertAlmostEqual(session.arm.backend.read().distance(motion.path[-1][1]), 0)

    def test_uncapped_spin_tracks_sim_samples_and_resumes_without_jumping(self) -> None:
        with open_hardware(**{**self.options, "max_relative_target": None}) as arm:
            motion = arm.start("spin")
            for _ in range(15):
                self._poll(motion)
                expected, _ = motion.sample(self.now)
                self.assertAlmostEqual(arm.backend.read().distance(expected), 0)
            self.assertAlmostEqual(arm.backend.read().wrist_roll, 45)
            self.advance(0.8)
            motion.poll()
            expected, _ = motion.sample(motion.since + 0.4)
            self.assertAlmostEqual(arm.backend.read().distance(expected), 0)
            motion.cancel()

    def test_uncapped_playback_does_not_rush_next_segment_after_lag(self) -> None:
        with open_hardware(**{**self.options, "max_relative_target": None}) as arm:
            motion = arm.start("spin")
            self.robot.send_action.side_effect = lambda action: action
            for _ in range(36):
                self._poll(motion)
            self.assertEqual(motion.index, 0)
            self.robot.send_action.side_effect = self.apply_action
            self._poll(motion)
            self.assertEqual(motion.index, 1)
            self._poll(motion)
            expected, _ = motion.sample(motion.since + motion.path[0][0] + 0.02)
            self.assertAlmostEqual(arm.backend.read().distance(expected), 0)
            motion.cancel()

    def test_robot_profile_requires_valid_local_settings(self) -> None:
        """Missing or invalid settings must never select simulation or open a driver."""
        local = self._robot_profile()
        with self.assertRaisesRegex(ValueError, "robot-base.local.yaml"):
            load_profile("so101/robot-base")
        for config in (
            {"arm": {"port": "mock-port"}},
            {"arm": {**self.options, "max_relative_target": 0}},
            {"arm": {**self.options, "type": "simulated"}},
            {"arm": self.options, "camera": {"type": "webcam"}},
        ):
            local.write_text(yaml.safe_dump(config))
            with self.subTest(config=config), self.assertRaises(ValueError):
                load_profile("so101/robot-base")
        self.driver.SO101Follower.assert_not_called()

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
            self.assertNotIn("close_timeout_s", sim.describe())
            self.assertEqual(hardware.describe(), {**sim.describe(), "visualizations": [], "close_timeout_s": 90})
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

    def _poll(self, motion: Playback, interval: float = 0.02) -> dict:
        self.advance(interval)
        return motion.poll()

    def finish(self, motion: Playback, interval: float = 0.02) -> None:
        for _ in range(4000):
            if self._poll(motion, interval)["status"] == "completed":
                return
        self.fail(f"{motion.name} never completed")

    def test_wrist_profile_uses_tracked_motion_from_encoder_feedback(self) -> None:
        local = self._robot_profile()
        local.write_text(yaml.safe_dump({"arm": self.options}))
        local.with_name("robot-with-camera.yaml").write_bytes((PROFILES / "so101/robot-with-camera.yaml").read_bytes())
        local.with_name("robot-with-camera.local.yaml").write_text("camera: {device: 4}")
        provider, _ = load_profile("so101/robot-with-camera")
        with provider.open() as session:
            self.assertFalse(session.arm.simulated)
            point = {"x": .8, "y": .5, "aspect": 1.5}
            for _ in range(2):
                expected = WristAim().correction(session.arm.backend.read(), point)
                self.finish(session.start("look_at", point))
                self.assertAlmostEqual(session.arm.backend.read().distance(expected), 0)
            self.finish(session.start("greet_image", {**point, "x": .5}))
            self.assertTrue(session.latest("body.posture")[1]["is_neutral"])

    def test_wrist_neutral_applies_at_startup_after_greeting_and_on_wake(self) -> None:
        local = self._robot_profile()
        local.write_text(yaml.safe_dump({"arm": self.options}))
        local.with_name("robot-with-camera.yaml").write_bytes((PROFILES / "so101/robot-with-camera.yaml").read_bytes())
        local.with_name("robot-with-camera.local.yaml").write_text(
            "camera: {device: 4, neutral_roll_deg: -90, neutral_down_deg: 15, roll_deg: 90}"
        )
        provider, _ = load_profile("so101/robot-with-camera")
        with provider.open() as session:
            expected = NEUTRAL.offset(0, 0, 0, 5, -90)
            self.assertEqual(session.arm.backend.read(), expected)
            self.assertTrue(session.latest("body.posture")[1]["is_neutral"])
            self.finish(session.start("look_at", {"x": .9, "y": .5, "aspect": 1.5}))
            self.assertEqual(session.arm.backend.read(), expected.offset(4, 0, 0, 0, 0))
            self.assertFalse(session.latest("body.posture")[1]["is_neutral"])
            self.finish(session.start("greet_image", {"x": .5, "y": .5, "aspect": 1.5}))
            self.assertEqual(session.arm.backend.read(), expected)
            session.set_rest(True)
            self.finish(session.start("droop", {}))
            self.finish(session.start("neutral", {}))
            self.assertEqual(session.arm.backend.read(), expected)
            self.assertTrue(session.latest("body.posture")[1]["is_neutral"])
        self.robot.bus.disable_torque.assert_called_once()

    def test_wrist_park_fits_the_advertised_close_timeout(self) -> None:
        # Neutral and the support both use -90 degrees. Droop rolls to +34 in between.
        self.options["park_ticks"]["wrist_roll"] = 976
        self.state["Present_Position"].update(self.options["park_ticks"])
        local = self._robot_profile()
        local.write_text(yaml.safe_dump({"arm": self.options}))
        profile = "robot-with-camera.yaml"
        local.with_name(profile).write_bytes((PROFILES / "so101" / profile).read_bytes())
        local.with_name("robot-with-camera.local.yaml").write_text("camera: {device: 4, neutral_roll_deg: -90}")
        provider, camera = load_profile("so101/robot-with-camera")
        self.assertNotIn("close_timeout_s", camera.describe())
        with provider.open():
            before = self.now
        elapsed = self.now - before
        self.assertGreater(elapsed, 20)
        self.assertLess(elapsed, provider.describe()["close_timeout_s"])
        self.robot.bus.disable_torque.assert_called_once()

    def test_feedback_visits_every_simulated_keyframe_under_one_degree_cap(self) -> None:
        args = {"x": 0.75, "y": 0.4, "aspect": 1.5}
        with open_hardware(**{**self.options, "max_relative_target": 1}) as arm:
            for name in ("nod", "shy", "curious", "excited", "spin", "stand", "droop", "neutral", "greet_image"):
                with self.subTest(name=name):
                    arguments = args if name == "greet_image" else {}
                    start = arm.backend.read()
                    expected = frames(name, start, arguments)
                    motion = arm.start(name, arguments)
                    before = start
                    reached = []
                    for _ in range(4000):
                        state = self._poll(motion)
                        actual = arm.backend.read()
                        self.assertLessEqual(actual.distance(before), 1.000001)
                        before = actual
                        if motion.index > len(reached):
                            reached.append(actual)
                        if state["status"] == "completed":
                            break
                    self.assertEqual(state["status"], "completed")
                    self.assertEqual(len(reached), len(expected))
                    for actual, (_, goal) in zip(reached, expected, strict=True):
                        self.assertAlmostEqual(actual.distance(goal), 0)
                    self.assertAlmostEqual(state["result"]["duration_s"], self.now - motion.since)
                    if name == "spin":
                        self.assertGreater(state["result"]["duration_s"], 21.6)

    def _limit_elbow(self, step: float) -> list[float]:
        errors = []

        def slow_elbow(action: dict) -> dict:
            current = self.position["elbow_flex.pos"]
            delta = action["elbow_flex.pos"] - current
            errors.append(abs(delta))
            self.position.update(action)
            self.position["elbow_flex.pos"] = current + max(-step, min(step, delta))
            return action

        self.robot.send_action.side_effect = slow_elbow
        return errors

    def test_slow_joint_extends_the_segment_only_while_progressing(self) -> None:
        with open_hardware(**self.options) as arm:
            self._limit_elbow(0.1)
            motion = arm.start("stand")
            for _ in range(150):
                self.assertEqual(self._poll(motion)["status"], "running")
                self.assertEqual(motion.index, 0)
            self.finish(motion)
            self.assertLessEqual(arm.backend.read().distance(STAND), 1)
            self.assertGreater(motion.elapsed, motion.duration + 2)
            self.robot.send_action.side_effect = self.apply_action

    def test_large_poll_gap_does_not_skip_reversal_or_advance_on_ack(self) -> None:
        with open_hardware(**self.options) as arm:
            motion = arm.start("nod")
            self.robot.send_action.side_effect = lambda action: action
            for _ in range(2):
                self.assertEqual(self._poll(motion, 1)["status"], "running")
                self.assertEqual(motion.index, 0)
                # The first snap target is farther than the configured two-degree step.
                expected = NEUTRAL.interpolate(motion.path[0][1], 2 / NEUTRAL.distance(motion.path[0][1]))
                self.robot.send_action.assert_called_with(arm.backend.action(expected))
            self.robot.send_action.side_effect = self.apply_action
            self.finish(motion)
            self.assertEqual(arm.backend.read(), NEUTRAL)

    def test_sway_loops_until_cancelled(self) -> None:
        with open_hardware(**self.options) as arm:
            motion = arm.start("sway")
            for _ in range(250):
                self.assertEqual(self._poll(motion)["status"], "running")
            motion.cancel()
            self.assertEqual(motion.poll()["status"], "cancelled")
            self.robot.bus.disable_torque.assert_not_called()

    def test_cancel_holds_feedback_and_old_handle_cannot_drive_new_motion(self) -> None:
        """Verify cancellation uses fresh feedback and stale handles stay inert."""
        with open_hardware(**self.options) as arm:
            self.now = 0.0
            self.position["shoulder_pan.pos"] = 16
            motion = arm.start("stand")
            self.assertAlmostEqual(motion.start.shoulder_pan, 16)
            self.now = 0.4
            arm.latest_state()
            self.robot.send_action.assert_not_called()
            self.position["shoulder_pan.pos"] = 12
            before = self.now
            motion.cancel()
            self.assertAlmostEqual(self.now - before, 0.1)
            self.assertEqual(motion.poll()["status"], "cancelled")
            self.robot.send_action.assert_called_once_with(self.position)
            current = arm.start("neutral")
            motion.poll()
            motion.cancel()
            self.assertEqual(self.robot.send_action.call_count, 1)
            self.position["shoulder_pan.pos"] = 0
            current.cancel()
            self.assertEqual(self.robot.send_action.call_count, 2)
        self.robot.disconnect.assert_called_once()

    def test_cancel_rejects_a_dropped_hold_and_blocks_handoff(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            motion = arm.start("stand")
            self.state["Goal_Position"]["shoulder_pan"] += 50
            self.robot.send_action.side_effect = lambda action: action  # Write returns without changing the goal.
            with self.assertRaisesRegex(RuntimeError, "hold target"):
                motion.cancel()
            self.assertTrue(arm.faulted)
            self.assertEqual(motion.status, "failed")
            with self.assertRaisesRegex(RuntimeError, "faulted"):
                arm.start("neutral")
        self.robot.bus.disable_torque.assert_not_called()

    def test_cancel_rejects_drift_during_hold_verification(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            motion = arm.start("stand")

            def drift(seconds: float) -> None:
                self.advance(seconds)
                self.state["Present_Position"]["elbow_flex"] += 1

            self.timer.sleep.side_effect = drift
            with self.assertRaisesRegex(RuntimeError, "hold target"):
                motion.cancel()
            self.assertTrue(arm.faulted)
        self.robot.bus.disable_torque.assert_not_called()

    def test_clipped_target_needs_measured_feedback(self) -> None:
        """Ignore command acknowledgements until the measured pose converges."""
        self.robot.send_action.side_effect = lambda action: dict(self.position)
        with open_hardware(**self.options) as arm:
            self.now = 0.0
            motion = arm.start("stand")
            self.now = 0.9
            self.assertEqual(motion.poll()["status"], "running")
            self.assertEqual(motion.index, 0)
            self.robot.send_action.side_effect = self.apply_action
            self.finish(motion)
            self.assertEqual(arm.backend.read(), STAND)

    def _offset_elbow(self, offset: float, *targets: float) -> None:
        def lagging(action: dict) -> dict:
            self.position.update(action)
            if action["elbow_flex.pos"] in targets:
                self.position["elbow_flex.pos"] += offset
            return action

        self.robot.send_action.side_effect = lagging

    def _neutral_with_offset(self, arm: Arm, offset: float) -> Playback:
        # Exercise a two-degree elbow correction independently of the jaw-only nod.
        self.position["elbow_flex.pos"] = NEUTRAL.elbow_flex + 2
        motion = arm.start("neutral")
        self._offset_elbow(offset, NEUTRAL.elbow_flex)
        return motion

    def test_neutral_accepts_stable_measured_offset_only_after_multiple_polls(self) -> None:
        with open_hardware(**self.options) as arm:
            motion = self._neutral_with_offset(arm, 1.120879)
            for _ in range(7):
                self._poll(motion, 0.1)
            self.advance(0.1)
            for _ in range(4):
                motion.poll()
                self.assertEqual(motion.index, 0)
                self.advance(0.021)
            motion.poll()
            self.assertEqual(motion.index, 1)
            self.finish(motion)
            self.assertEqual(motion.status, "completed")
            self.assertFalse(arm.faulted)
        self.robot.bus.disable_torque.assert_called_once()

    def test_curious_holds_an_offset_elbow_through_wrist_turn_and_repeated_lean(self) -> None:
        with open_hardware(**{**self.options, "max_relative_target": None}) as arm:
            motion = arm.start("curious")
            self._offset_elbow(1.263736, 19, -9)
            reached = []
            for _ in range(160):
                status = self._poll(motion)["status"]
                if motion.index > len(reached):
                    reached.append((self.now, arm.backend.read()))
                if status == "completed":
                    break
            self.assertEqual(len(reached), 5)
            self.assertEqual(reached[0][1].elbow_flex, reached[1][1].elbow_flex)
            self.assertNotEqual(reached[0][1].wrist_roll, reached[1][1].wrist_roll)
            self.assertAlmostEqual(reached[2][1].elbow_flex, -7.736264)
            self.assertEqual(reached[2][1], reached[3][1])
            self.assertAlmostEqual(reached[3][0] - reached[2][0], 0.34)
            self.assertFalse(arm.faulted)
            self.robot.send_action.side_effect = self.apply_action
            self.finish(arm.start("neutral"))
        self.robot.bus.disable_torque.assert_called_once()

    def test_neutral_does_not_require_more_travel_when_already_within_stable_tolerance(self) -> None:
        with open_hardware(**self.options) as arm:
            self.position["elbow_flex.pos"] += 1.36
            self.robot.send_action.side_effect = lambda action: action
            motion = arm.start("neutral")
            self.finish(motion)
            self.assertTrue(arm.latest_state()[1]["is_neutral"])
            self.assertGreaterEqual(motion.elapsed, motion.duration + 0.08)
            self.robot.send_action.side_effect = self.apply_action

    def test_stable_miss_during_hold_does_not_lock_the_session(self) -> None:
        with open_hardware(**self.options) as arm:
            motion = arm.start("curious")
            for _ in range(200):
                self._poll(motion)
                if motion.index == 3:
                    break
            self.assertEqual(motion.index, 3)
            self.position["elbow_flex.pos"] += 1.7
            self.robot.send_action.side_effect = lambda action: action
            with self.assertRaisesRegex(KeyframeMiss, "curious at keyframe 4"):
                self.finish(motion)
            self.assertFalse(arm.faulted)
            self.robot.send_action.side_effect = self.apply_action
            self.finish(arm.start("neutral"))
        self.robot.bus.disable_torque.assert_called_once()

    def test_settled_miss_fails_only_that_gesture_and_keeps_parking_available(self) -> None:
        with open_hardware(**self.options) as arm:
            motion = self._neutral_with_offset(arm, 1.7)
            with self.assertRaisesRegex(KeyframeMiss, "neutral at keyframe 1, elbow_flex error 1.70"):
                self.finish(motion)
            self.assertEqual(motion.status, "failed")
            self.assertIsNone(arm.active)
            self.assertFalse(arm.faulted)
            self.robot.send_action.assert_called_with(self.position)
            self.robot.bus.disable_torque.assert_not_called()
            self.robot.send_action.side_effect = self.apply_action
            self.finish(arm.start("neutral"))
        self.robot.bus.disable_torque.assert_called_once()

    def test_unconfirmed_hold_after_small_miss_blocks_motion_and_parking(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            motion = self._neutral_with_offset(arm, 1.7)
            self.state["Goal_Position"]["elbow_flex"] += 4
            with self.assertRaisesRegex(RuntimeError, "hold could not be confirmed"):
                self.finish(motion)
            self.assertTrue(arm.faulted)
            with self.assertRaisesRegex(RuntimeError, "faulted"):
                arm.start("neutral")
        self.robot.bus.disable_torque.assert_not_called()

    def test_stationary_elbow_without_progress_is_still_a_stall(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            self.position["elbow_flex.pos"] += 2
            motion = arm.start("neutral")
            self.robot.send_action.side_effect = lambda action: action
            with self.assertRaisesRegex(TimeoutError, "stalled"):
                self.finish(motion)
            self.assertTrue(arm.faulted)
        self.robot.bus.disable_torque.assert_not_called()

    def test_wobbling_near_target_does_not_advance_or_recover(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            motion = arm.start("neutral")

            def wobble(action: dict) -> dict:
                self.position.update(action)
                self.position["elbow_flex.pos"] += 1.2 if self.robot.send_action.call_count % 2 else 1.48
                return action

            self.robot.send_action.side_effect = wobble
            with self.assertRaisesRegex(TimeoutError, "stalled"):
                self.finish(motion)
            self.assertEqual(motion.index, 0)
            self.assertTrue(arm.faulted)
        self.robot.bus.disable_torque.assert_not_called()

    def test_motor_fault_prevents_accepting_a_stable_offset(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            motion = self._neutral_with_offset(arm, 1.12)
            self.state["Status"]["elbow_flex"] = 1
            with self.assertRaisesRegex(RuntimeError, "hold could not be confirmed"):
                self.finish(motion)
            self.assertTrue(arm.faulted)
            self.assertEqual(motion.index, 0)
        self.robot.bus.disable_torque.assert_not_called()

    def test_driver_timeout_is_never_a_recoverable_keyframe_miss(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            motion = self._neutral_with_offset(arm, 1.7)
            self.robot.get_observation.side_effect = [TimeoutError("bus timeout"), self.position.copy()]
            with self.assertRaisesRegex(TimeoutError, "bus timeout"):
                motion.poll()
            self.assertTrue(arm.faulted)
        self.robot.bus.disable_torque.assert_not_called()

    def test_stalled_follower_times_out_and_blocks_further_motion(self) -> None:
        """Require a new hardware session after the settling deadline."""
        self.robot.send_action.side_effect = lambda action: action
        with self.assertRaisesRegex(RuntimeError, "faulted"), open_hardware(**self.options) as arm:
            self.now = 0.0
            motion = arm.start("stand")
            self.now = 0.9
            self.assertEqual(motion.poll()["status"], "running")
            self.now = 3
            with self.assertRaises(TimeoutError):
                motion.poll()
            self.robot.send_action.assert_called_with(self.position)
            with self.assertRaisesRegex(RuntimeError, "faulted"):
                motion = arm.start("stand")
        self.assertEqual(motion.status, "failed")
        self.assertIsNone(arm.active)
        self.assertTrue(arm.faulted)
        self.robot.disconnect.assert_called_once()

    def test_park_measurement_only_reads_registers(self) -> None:
        self.assertEqual(read_park("mock-port", "fixture"), self.options["park_ticks"])
        self.robot.bus.enable_torque.assert_not_called()
        self.robot.bus.disable_torque.assert_not_called()
        self.robot.bus.sync_write.assert_not_called()
        self.robot.send_action.assert_not_called()
        self.robot.disconnect.assert_called_once()

    def test_unsteady_support_prevents_capture_and_enable(self) -> None:
        def shifted(seconds):
            self.state["Present_Position"]["elbow_flex"] += 3

        self.timer.sleep.side_effect = shifted
        with self.assertRaisesRegex(RuntimeError, "moved"):
            read_park("mock-port", "fixture")
        with self.assertRaisesRegex(RuntimeError, "moved"), open_hardware(**self.options):
            self.fail()
        self.robot.bus.sync_write.assert_not_called()
        self.robot.bus.enable_torque.assert_not_called()

    def test_powered_session_transitions_and_releases_only_at_park(self) -> None:
        self.position["elbow_flex.pos"] = 24
        with open_hardware(**self.options) as arm:
            self.assertTrue(arm.latest_state()[1]["is_neutral"])
            self.assertTrue(all(self.state["Torque_Enable"].values()))
            targets = [c.args[0]["elbow_flex.pos"] for c in self.robot.send_action.call_args_list]
            self.assertEqual(targets[0], 24)
            self.assertEqual(targets[-1], NEUTRAL.elbow_flex)
            self.assertTrue(all(0 <= a - b <= 0.361 for a, b in zip(targets, targets[1:])))
            for _ in range(2):
                nod = arm.start("nod")
                self.finish(nod)
                self.robot.bus.disable_torque.assert_not_called()
                self.assertTrue(all(self.state["Torque_Enable"].values()))
        self.assertAlmostEqual(self.position["elbow_flex.pos"], -800 * 360 / 4095)
        self.robot.bus.disable_torque.assert_called_once()
        self.assertFalse(any(self.state["Torque_Enable"].values()))

    def test_slow_elbow_paces_the_whole_transition(self) -> None:
        self.position.update({"elbow_flex.pos": 86, "shoulder_lift.pos": -75})
        errors = self._limit_elbow(0.28)
        with open_hardware(**self.options) as arm:
            self.assertTrue(arm.latest_state()[1]["is_neutral"])
        self.assertGreater(max(errors), 1.5)
        self.assertLess(max(errors), 1.87)
        self.assertAlmostEqual(self.position["elbow_flex.pos"], -800 * 360 / 4095)
        self.robot.bus.disable_torque.assert_called_once()

    def test_elbow_lag_crossing_old_threshold_keeps_all_axes_moving(self) -> None:
        self.position.update({"elbow_flex.pos": 64, "shoulder_lift.pos": -63})
        commands = []

        def lagging(action: dict) -> dict:
            elbow = action["elbow_flex.pos"]
            commands.append((elbow, action["shoulder_lift.pos"]))
            self.position.update(action)
            if 14 < elbow < 54:
                # Samples from the middle of the measured lift to Neutral.
                self.position["elbow_flex.pos"] += (1.68, 1.24, 1.44, 1.50, 1.15, 1.41, 1.56)[len(commands) % 7]
            return action

        self.robot.send_action.side_effect = lagging
        with open_hardware(**self.options):
            self.robot.send_action.side_effect = self.apply_action
            middle = [(elbow, lift) for elbow, lift in commands if 15 < elbow < 53]
            self.assertGreater(len(middle), 100)
            for elbow, lift in middle:
                self.assertAlmostEqual(64 - elbow, 2 * (lift + 63))
            steps = [a[0] - b[0] for a, b in zip(middle, middle[1:])]
            self.assertGreater(min(steps), 0)
            self.assertLessEqual(max(steps), 0.361)
            self.assertLess(max(abs(b - a) for a, b in zip(steps, steps[1:])), 0.05)

    def test_slow_approach_leaves_full_settling_window(self) -> None:
        self.position["elbow_flex.pos"] = 40
        arrived = None

        def delayed(action: dict) -> dict:
            nonlocal arrived
            self.position.update(action)
            if action["elbow_flex.pos"] == NEUTRAL.elbow_flex and arrived is None:
                arrived = self.now
            if arrived is None or self.now - arrived < 1.5:
                self.position["elbow_flex.pos"] += 1.36
            return action

        self.robot.send_action.side_effect = delayed
        with open_hardware(**self.options) as arm:
            self.robot.send_action.side_effect = self.apply_action
            self.assertTrue(arm.latest_state()[1]["is_neutral"])
            self.assertGreater(self.now - 0.4, 3.0 + 2.0)  # Exclude the stationary startup check.
            self.assertGreaterEqual(self.now - arrived, 1.5)

    def test_persistent_endpoint_error_times_out_without_releasing(self) -> None:
        self.position["elbow_flex.pos"] += 1.36
        self.robot.send_action.side_effect = lambda action: action
        with self.assertRaisesRegex(TimeoutError, "did not settle.*elbow_flex"), open_hardware(**self.options):
            self.fail()
        self.assertAlmostEqual(self.now, 0.4 + 1.36 / 12 + 2, delta=0.05)
        self.robot.bus.disable_torque.assert_not_called()

    def test_progressing_startup_reaches_final_command_then_accepts_stable_elbow(self) -> None:
        self.position["elbow_flex.pos"] = 94
        final_commands = []

        def loaded(action: dict) -> dict:
            self.position.update(action)
            elbow = action["elbow_flex.pos"]
            if elbow == NEUTRAL.elbow_flex:
                final_commands.append(self.now)
            self.position["elbow_flex.pos"] = min(94, elbow + (1.36 if final_commands else 1.45))
            return action

        self.robot.send_action.side_effect = loaded
        with open_hardware(**self.options) as arm:
            self.robot.send_action.side_effect = self.apply_action
            self.assertGreater(final_commands[0] - 0.4, 90 / 12 + 2)
            self.assertAlmostEqual(self.now - final_commands[0], 2, delta=0.03)
            _, state = arm.latest_state()
            self.assertTrue(state["is_neutral"])
            self.assertIsNone(state["motion"])
            self.assertAlmostEqual(state["joints_deg"]["elbow_flex"], 5.36)
            self.robot.bus.disable_torque.assert_not_called()
            self.position["elbow_flex.pos"] += 0.15
            self.assertFalse(arm.latest_state()[1]["is_neutral"])
        self.robot.bus.disable_torque.assert_called_once()

    def test_startup_rejects_excess_or_unstable_neutral_error(self) -> None:
        for joint, offsets in (
            ("shoulder_lift.pos", (1.1,)),
            ("elbow_flex.pos", (1.51,)),
            ("elbow_flex.pos", (1.2, 1.5)),
        ):
            with self.subTest(joint=joint, offsets=offsets):
                self.position.update({"elbow_flex.pos": 20, "shoulder_lift.pos": -33})

                def drift(action: dict) -> dict:
                    self.position.update(action)
                    if action["elbow_flex.pos"] == NEUTRAL.elbow_flex:
                        self.position[joint] += offsets[self.robot.send_action.call_count % len(offsets)]
                    return action

                self.robot.send_action.side_effect = drift
                with self.assertRaisesRegex(TimeoutError, "did not settle"), open_hardware(**self.options):
                    self.fail()
                self.robot.bus.disable_torque.assert_not_called()
                self.state["Torque_Enable"].update(dict.fromkeys(JOINTS, 0))

    def test_continuous_slow_progress_cannot_extend_startup_indefinitely(self) -> None:
        self.position["elbow_flex.pos"] = 94

        def too_slow(action: dict) -> dict:
            self.position["elbow_flex.pos"] = min(94, action["elbow_flex.pos"] + 1.75)
            return action

        self.robot.send_action.side_effect = too_slow
        with self.assertRaisesRegex(TimeoutError, "transition timed out"), open_hardware(**self.options):
            self.fail()
        self.assertAlmostEqual(self.now - 0.4, 17, delta=0.03)
        self.robot.bus.disable_torque.assert_not_called()

    def test_fault_or_wrong_mode_never_energizes(self) -> None:
        for register, value in (("Status", 1), ("Operating_Mode", 1), ("Torque_Enable", 1)):
            with self.subTest(register=register), patch.dict(self.state[register], {"wrist_roll": value}):
                with self.assertRaises(RuntimeError), open_hardware(**self.options):
                    self.fail()
        self.robot.bus.enable_torque.assert_not_called()
        self.robot.bus.sync_write.assert_not_called()
        self.robot.bus.disable_torque.assert_not_called()

    def test_preload_read_failure_warns_about_torque_and_stops(self) -> None:
        read = self.robot.bus.sync_read.side_effect

        def missed_goal(name: str, *, normalize: bool, num_retry: int) -> dict:
            self.assertFalse(normalize)
            self.assertEqual(num_retry, self.robot.config.num_read_retries)
            if name == "Goal_Position":
                raise ConnectionError("motor 5 timed out")
            return read(name, normalize=normalize)

        self.robot.bus.sync_read.side_effect = missed_goal
        with self.assertLogs("so101_sdk.backends.parking", "ERROR") as logs:
            with self.assertRaisesRegex(ConnectionError, "motor 5"), open_hardware(**self.options):
                self.fail()
        self.assertIn("torque may still be on", logs.output[-1])
        self.robot.bus.sync_write.assert_called_once()
        self.robot.bus.enable_torque.assert_not_called()
        self.robot.bus.disable_torque.assert_not_called()
        self.robot.send_action.assert_not_called()

    def test_preload_mismatch_blocks_explicit_enable(self) -> None:
        self.robot.bus.sync_write.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "starting targets"), open_hardware(**self.options):
            self.fail()
        self.robot.bus.enable_torque.assert_not_called()

    def test_drift_while_preloading_never_enables(self) -> None:
        write = self.robot.bus.sync_write.side_effect

        def slip(*args, **kwargs):
            write(*args, **kwargs)
            self.state["Present_Position"]["elbow_flex"] += 5

        self.robot.bus.sync_write.side_effect = slip
        with self.assertRaisesRegex(RuntimeError, "moved"), open_hardware(**self.options):
            self.fail()
        self.robot.bus.enable_torque.assert_not_called()

    def test_controller_error_still_parks_a_healthy_arm(self) -> None:
        with self.assertNoLogs("so101_sdk.backends.parking", "ERROR"):
            with self.assertRaisesRegex(ValueError, "controller"), open_hardware(**self.options):
                self.position["elbow_flex.pos"] = 12
                raise ValueError("controller failed")
        self.assertAlmostEqual(self.position["elbow_flex.pos"], -800 * 360 / 4095)
        self.robot.bus.disable_torque.assert_called_once()

    def test_stalled_startup_does_not_yield_or_cut_power(self) -> None:
        self.position["elbow_flex.pos"] += 3
        self.robot.send_action.side_effect = lambda action: action
        with TemporaryDirectory() as folder:
            output = Path(folder) / "arm.jsonl"
            with (
                self.assertRaisesRegex(TimeoutError, "transition timed out.*elbow_flex"),
                open_hardware(**self.options, measurements=output),
            ):
                self.fail()
            end = json.loads(output.read_text().splitlines()[-1])
            self.assertEqual((end["name"], end["status"]), ("startup_neutral", "failed"))
            self.assertIn("elbow_flex", end["error"])
        for call in self.robot.send_action.call_args_list:
            self.assertLessEqual(abs(call.args[0]["elbow_flex.pos"] - self.position["elbow_flex.pos"]), 2.0)
        self.assertAlmostEqual(self.now, 0.4 + 3 / 12 + 2, delta=0.03)
        self.robot.bus.disable_torque.assert_not_called()
        self.robot.disconnect.assert_called_once()

    def test_park_failure_does_not_release_suspended_arm(self) -> None:
        def slip(action):
            self.position["elbow_flex.pos"] += 8
            return action

        with self.assertRaisesRegex(RuntimeError, "tracking.*elbow_flex"), open_hardware(**self.options):
            self.position["elbow_flex.pos"] = 40
            self.robot.send_action.side_effect = slip
        self.robot.bus.disable_torque.assert_not_called()
        self.robot.disconnect.assert_called_once()

    def test_verify_raw_park_position_before_release(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "park position"), open_hardware(**self.options):
            self.state["Present_Position"]["gripper"] += 15
        self.robot.bus.disable_torque.assert_not_called()

    def test_moving_within_park_tolerance_prevents_release(self) -> None:
        def drift(seconds: float) -> None:
            self.advance(seconds)
            if seconds == 0.04:
                self.state["Present_Position"]["wrist_roll"] += 1

        with self.assertRaisesRegex(RuntimeError, "not settled"), open_hardware(**self.options):
            self.timer.sleep.side_effect = drift
        self.robot.bus.disable_torque.assert_not_called()

    def test_missing_calibration_never_connects(self) -> None:
        """Reject a missing calibration before opening a serial port."""
        self.robot.calibration = {}
        with self.assertRaisesRegex(RuntimeError, "calibration"), open_hardware(**self.options):
            self.fail()
        self.robot.bus.connect.assert_not_called()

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
            ("park_ticks", {}),
            ("park_ticks", dict.fromkeys(JOINTS, 4096)),
            ("park_ticks", dict.fromkeys(JOINTS, True)),
        ):
            with (
                self.subTest(key=key),
                self.assertRaises(ValueError),
                open_hardware(**{**self.options, key: value}),
            ):
                self.fail()
        self.robot.bus.connect.assert_not_called()

    def test_unreachable_shutdown_path_rejected_before_power(self) -> None:
        self.robot.calibration["elbow_flex"].range_max = 1500
        with self.assertRaisesRegex(ValueError, "elbow_flex"), open_hardware(**self.options):
            self.fail()
        self.robot.bus.enable_torque.assert_not_called()
        self.robot.bus.sync_write.assert_not_called()

    def test_reject_bad_park_or_start_before_power(self) -> None:
        for ticks in (self.options["park_ticks"], self.state["Present_Position"]):
            with patch.dict(ticks, {"gripper": 499}):
                with self.assertRaisesRegex(ValueError, "gripper"), open_hardware(**self.options):
                    self.fail()
        self.robot.bus.enable_torque.assert_not_called()
        self.robot.bus.sync_write.assert_not_called()

    def test_starts_away_from_park_then_folds_and_releases_at_taught_pose(self) -> None:
        self.state["Present_Position"].update(shoulder_pan=2500, elbow_flex=3400)
        self.position.update({"shoulder_pan.pos": 500 * 360 / 4095, "elbow_flex.pos": 1400 * 360 / 4095})
        start = self.state["Present_Position"].copy()
        self.robot.calibration["gripper"].drive_mode = 1
        with open_hardware(**self.options) as arm:
            self.robot.bus.sync_write.assert_called_once_with("Goal_Position", start, normalize=False)
            self.assertTrue(arm.latest_state()[1]["is_neutral"])
            self.robot.send_action.reset_mock()
            pending = arm.start("spin")

            def follow_command(action: dict) -> dict:
                # Mirror the fixture's degree calibration and inverted gripper in both raw registers.
                ticks = {k: round(2000 + action[f"{k}.pos"] * 4095 / 360) for k in JOINTS if k != "gripper"}
                ticks["gripper"] = round(3500 - 30 * action["gripper.pos"])
                self.state["Present_Position"].update(ticks)
                self.state["Goal_Position"].update(ticks)
                return self.apply_action(action)

            self.robot.send_action.side_effect = follow_command
        self.assertEqual(pending.status, "cancelled")
        commands = [call.args[0] for call in self.robot.send_action.call_args_list]
        fold = frames("droop", NEUTRAL, {})[0][1]
        self.assertLess(commands.index(arm.backend.action(fold)), commands.index(arm.backend.action(DROOP)))
        self.assertAlmostEqual(commands[-1]["elbow_flex.pos"], -800 * 360 / 4095)
        self.assertAlmostEqual(commands[-1]["gripper.pos"], 100 * (1 - 700 / 3000))
        self.robot.bus.disable_torque.assert_called_once()

    def test_spin_checks_both_calibrated_axes_before_moving(self) -> None:
        for joint in ("wrist_roll", "shoulder_pan"):
            self.position.update({f"{k}.pos": v for k, v in asdict(NEUTRAL).items()})
            self.position["gripper.pos"] = (NEUTRAL.gripper + 10) * 100 / 110
            with self.subTest(joint=joint), patch.object(self.robot.calibration[joint], "range_max", 1500):
                with open_hardware(**self.options) as arm:
                    self.robot.send_action.reset_mock()
                    with self.assertRaisesRegex(ValueError, joint):
                        arm.start("spin")
                    self.robot.send_action.assert_not_called()

    def test_invalid_calibration_rejected_before_connection(self) -> None:
        for key, value in (("range_min", 3500), ("range_max", 4096), ("id", 7)):
            with self.subTest(key=key), patch.object(self.robot.calibration["gripper"], key, value):
                with self.assertRaisesRegex(RuntimeError, "calibration"), open_hardware(**self.options):
                    self.fail()
        self.robot.bus.connect.assert_not_called()

    def test_driver_uses_its_own_resolution_and_relative_target(self) -> None:
        self.robot.bus.resolution.return_value = 7000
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
            motion = arm.start("stand")
        self.assertEqual(motion.status, "failed")
        self.assertIsNone(arm.active)
        self.assertTrue(arm.faulted)
        self.robot.disconnect.assert_called_once()
