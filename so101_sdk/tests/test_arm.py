"""SDK regression tests, no devices, display or network required."""

import unittest
from math import radians
from pathlib import Path
from xml.etree import ElementTree

from behavior_adapter import schemas

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider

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
        self.assertAlmostEqual(held["joints_deg"]["elbow_flex"], -6)
        self.now = 20.0
        self.assertEqual(held, self.arm.latest_state()[1])
        reset = self.arm.start("neutral")
        motion.cancel()
        self.assertEqual(reset.poll()["status"], "running")
        self.now += 1
        self.assertEqual(reset.poll()["status"], "completed")
        self.assertTrue(self.arm.latest_state()[1]["is_neutral"])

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
