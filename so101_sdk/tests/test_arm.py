"""SDK regression tests, no devices, display or network required."""

import unittest
from dataclasses import replace
from math import radians
from pathlib import Path
from xml.etree import ElementTree

from behavior_adapter import schemas

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider
from so101_sdk.motions import DROOP, JOINTS, LEVEL, NEUTRAL, STAND, target
from so101_sdk.playback import Playback

MODEL = Path(__file__).resolve().parents[1] / "sim/model/arm.urdf"


class ArmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 0.0
        self.arm = Arm(lambda: self.now)

    def test_cancel_holds_interpolated_position_and_old_handle_cannot_stop_new_motion(self) -> None:
        motion = self.arm.start("stand")
        with self.assertRaises(RuntimeError):
            self.arm.start("nod")
        self.now = 0.4
        motion.cancel()
        held = self.arm.latest_state()[1]
        self.assertIsNone(held["motion"])
        self.assertAlmostEqual(held["joints_deg"]["elbow_flex"], (NEUTRAL.elbow_flex + STAND.elbow_flex) / 2)
        self.now = 20.0
        self.assertEqual(held, self.arm.latest_state()[1])
        reset = self.arm.start("neutral")
        motion.cancel()
        self.assertEqual(reset.poll()["status"], "running")
        self.now += 1
        self.assertEqual(reset.poll()["status"], "completed")
        self.assertTrue(self.arm.latest_state()[1]["is_neutral"])

    def test_spin_turns_base_and_wrist_together_three_times(self) -> None:
        for start in (NEUTRAL, DROOP):
            with self.subTest(start=start):
                motion = Playback(self.arm, "spin", {}, start, 0)
                elapsed = 0.0
                turns = []
                for seconds, pose in motion.path:
                    halfway, _ = motion.sample(elapsed + seconds / 2)
                    self.assertEqual(
                        replace(halfway, shoulder_pan=start.shoulder_pan, wrist_roll=start.wrist_roll), start
                    )
                    if start == NEUTRAL:
                        self.assertAlmostEqual(halfway.shoulder_pan, halfway.wrist_roll * 0.6)
                    turns.append((pose.shoulder_pan, pose.wrist_roll))
                    elapsed += seconds
                self.assertEqual(turns, [(54, 90), (-54, -90), (start.shoulder_pan, start.wrist_roll)] * 3)
                self.assertEqual(motion.sample(elapsed), (start, True))

    def test_spin_can_restart_from_a_cancelled_roll(self) -> None:
        motion = self.arm.start("spin")
        self.now = 0.6
        motion.cancel()
        held = self.arm.latest_state()[1]
        self.assertAlmostEqual(held["joints_deg"]["shoulder_pan"], 54)
        self.assertAlmostEqual(held["joints_deg"]["wrist_roll"], 90)
        restarted = self.arm.start("spin")
        self.now += restarted.duration + 0.01
        self.assertEqual(restarted.poll()["status"], "completed")
        self.assertEqual(self.arm.latest_state()[1], held)

    def test_session_close_stops_sway(self) -> None:
        provider = ArmProvider(self.arm)
        with provider.open() as session:
            handle = session.start("sway", {})
            self.now += 5
            self.assertEqual(handle.poll()["status"], "running")
        self.assertEqual(handle.poll()["status"], "cancelled")
        with self.assertRaises(ValueError):
            session.start("neutral", {})

    def test_idle_shift_accepts_the_shared_duration_range(self) -> None:
        for args in ({}, {"duration_s": 1}, {"duration_s": 30}):
            motion = self.arm.start("idle_shift", args)
            self.now += args.get("duration_s", 5)
            self.assertEqual(motion.poll()["status"], "completed")
        for duration in (0, 31):
            with self.assertRaises(ValueError):
                self.arm.start("idle_shift", {"duration_s": duration})

    def test_invalid_targets_never_start(self) -> None:
        for bad in ({"x": 1.1}, {"y": False}, {"aspect": 0}, {"aspect": float("nan")}, {"z": 1}):
            with self.assertRaises(ValueError):
                self.arm.start("greet_image", {"x": 0, "y": 0, "aspect": 1, **bad})
        self.assertIsNone(self.arm.active)

    def test_greeting_snaps_twice_on_the_face_bearing(self) -> None:
        for x in (0.1, 0.9):
            point = {"x": x, "y": 0.4, "aspect": 1.5}
            motion = self.arm.start("greet_image", point)
            bearing = target(point).shoulder_pan
            opened = False
            snaps = 0
            for i in range(201):
                pose, _ = motion.sample(motion.since + i * motion.duration / 200)
                if pose.gripper > 25:
                    opened = True
                if opened:
                    self.assertAlmostEqual(pose.shoulder_pan, bearing)
                    if pose.gripper < 8:
                        snaps += 1
                        opened = False
            self.assertEqual(snaps, 2)
            self.now += motion.duration + 0.01
            self.assertTrue(self.arm.latest_state()[1]["is_neutral"])

    def test_idle_runs_one_sequence_at_every_scheduled_duration(self) -> None:
        for duration in range(5, 11):
            with self.subTest(duration=duration):
                motion = Playback(self.arm, "idle_shift", {"duration_s": duration}, STAND, 0)
                poses = [pose for _, pose in motion.path]
                self.assertGreater(poses[0].shoulder_pan, 0)
                self.assertEqual(sum(p == poses[2] for p in poses), 2)
                self.assertGreater(poses[2].wrist_flex, poses[0].wrist_flex)
                self.assertLess(poses[-3].shoulder_pan, 0)
                self.assertLess(poses[-2].elbow_flex, STAND.elbow_flex)
                self.assertNotIn(STAND, poses[:-1])
                self.assertTrue(all(p.gripper == STAND.gripper for p in poses))
                self.assertEqual(motion.duration, duration)
                self.assertEqual(motion.sample(duration), (STAND, True))

    def test_idle_can_yield_mid_sequence(self) -> None:
        idle = self.arm.start("idle_shift", {"duration_s": 8})
        self.now = 2
        idle.cancel()
        self.assertEqual(idle.poll()["status"], "cancelled")
        self.assertEqual(self.arm.start("nod").poll()["status"], "running")

    def test_neutral_tilts_down_but_fixed_camera_center_stays_level(self) -> None:
        self.assertEqual(NEUTRAL.shoulder_lift + NEUTRAL.elbow_flex + NEUTRAL.wrist_flex, 10)
        self.assertEqual(LEVEL.shoulder_lift + LEVEL.elbow_flex + LEVEL.wrist_flex, 0)
        self.assertEqual(target({"x": 0.5, "y": 0.5, "aspect": 1.5}), LEVEL)
        self.assertEqual(self.arm.backend.read(), NEUTRAL)

    def test_nod_snaps_once_and_holds_the_camera_at_any_bearing(self) -> None:
        for start in (NEUTRAL, replace(STAND, shoulder_pan=-17, wrist_roll=25, gripper=19)):
            motion = Playback(self.arm, "nod", {}, start, 0)
            self.assertEqual([p.gripper for _, p in motion.path], [31, 5, start.gripper])
            for i in range(61):
                pose, _ = motion.sample(i * motion.duration / 60)
                self.assertEqual(replace(pose, gripper=start.gripper), start)
            self.assertEqual(motion.path[-1][1], start)

    def test_excited_chomps_at_both_peaks(self) -> None:
        motion = self.arm.start("excited")
        self.assertGreater(motion.duration, 3)
        peaks = [p for _, p in motion.path if p.elbow_flex < 0 and p.gripper < 10]
        self.assertEqual(len(peaks), 2)
        self.assertLess(peaks[0].shoulder_pan * peaks[1].shoulder_pan, 0)

    def test_sway_crosses_loop_boundary_without_stopping_or_drifting(self) -> None:
        motion = self.arm.start("sway")
        end = motion.duration
        self.assertEqual(motion.sample(end), (NEUTRAL, False))
        left = motion.sample(end - 0.001)[0].shoulder_pan
        right = motion.sample(end + 0.001)[0].shoulder_pan
        self.assertGreater(right, 0.02)
        self.assertAlmostEqual(-left, right)

    def test_interpolation_stays_within_each_validated_segment(self) -> None:
        args = {schemas.EMPTY: {}, schemas.IDLE_SHIFT: {"duration_s": 5},
                schemas.IMAGE_POINT: {"x": 1, "y": 0, "aspect": 0.5}}
        for name, spec in ArmProvider(self.arm).describe()["operations"].items():
            for start in (NEUTRAL, STAND, DROOP):
                motion = Playback(self.arm, name, args[spec["input"]], start, 0)
                before = start
                elapsed = 0.0
                for seconds, after in motion.path:
                    for i in range(1, 20):
                        sample, _ = motion.sample(elapsed + seconds * i / 20)
                        for joint in JOINTS:
                            a, b = getattr(before, joint), getattr(after, joint)
                            self.assertLessEqual(min(a, b) - 1e-9, getattr(sample, joint))
                            self.assertLessEqual(getattr(sample, joint), max(a, b) + 1e-9)
                    before = after
                    elapsed += seconds

    def test_gestures_return_to_start(self) -> None:
        self.arm.start("stand")
        self.now += 1
        pose = self.arm.latest_state()[1]
        for name in ("nod", "shy", "excited", "curious"):
            motion = self.arm.start(name)
            self.now += 4
            self.assertEqual(motion.poll()["result"]["action"], name)
            self.assertEqual(self.arm.latest_state()[1], pose)

    @unittest.skipUnless(MODEL.is_file(), "Install the upstream model with sim/setup_model.py")
    def test_sampled_joint_limits(self) -> None:
        limits = {joint.attrib["name"]: joint.find("limit").attrib
                  for joint in ElementTree.parse(MODEL).iter("joint") if joint.get("type") == "revolute"}
        cases = {schemas.EMPTY: {}, schemas.IDLE_SHIFT: {"duration_s": 5},
                 schemas.IMAGE_POINT: {"x": 1, "y": 1, "aspect": 0.5}}
        for name, spec in ArmProvider(self.arm).describe()["operations"].items():
            schema = spec["input"]
            handle = self.arm.start(name, cases[schema])
            for _ in range(51):
                joints = self.arm.latest_state()[1]["joints_deg"]
                self.assertEqual(joints.keys(), limits.keys())
                for key, angle in joints.items():
                    self.assertLessEqual(float(limits[key]["lower"]), radians(angle))
                    self.assertLessEqual(radians(angle), float(limits[key]["upper"]))
                self.now += 0.1
            handle.cancel()
