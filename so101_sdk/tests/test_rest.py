"""Sleep and wake stay local to each SDK instance."""

import unittest
from unittest.mock import MagicMock

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider, LaptopProvider
from so101_sdk.laptop import Laptop


class RestTests(unittest.TestCase):
    def test_arm_holds_pose_and_only_accepts_rest_motions(self) -> None:
        arm = Arm(lambda: 0.0)
        provider = ArmProvider(arm)
        with provider.open() as session:
            self.assertFalse(session.adopt_rest())
            motion = session.start("sway", {})
            session.set_rest(True)
            self.assertEqual(motion.poll()["status"], "cancelled")
            with self.assertRaisesRegex(RuntimeError, "resting"):
                session.start("nod", {})
            session.start("droop", {}).cancel()
        with self.assertRaises(ValueError):
            session.set_rest(False)
        with provider.open() as fresh:
            self.assertTrue(fresh.adopt_rest())
            fresh.start("neutral", {}).cancel()
            fresh.set_rest(False)
            fresh.start("nod", {})

    def test_laptop_closes_and_blocks_all_devices_until_wake(self) -> None:
        camera, mic, speaker = MagicMock(), MagicMock(), MagicMock()
        provider = LaptopProvider(Laptop(camera, mic, speaker))
        with provider.open() as session:
            session.latest("camera.rgb")
            session.read_since("audio.input", None)
            session.start("stream_audio", {})
            session.set_rest(True)
            session.set_rest(True)
            with self.assertRaisesRegex(RuntimeError, "resting"):
                session.latest("camera.rgb")
            with self.assertRaisesRegex(RuntimeError, "resting"):
                session.read_since("audio.input", None)
            with self.assertRaisesRegex(RuntimeError, "resting"):
                session.start("play_audio", {"samples": [0.]})
            for device in (camera, mic, speaker):
                device.open.return_value.__exit__.assert_called_once()
        with self.assertRaises(ValueError):
            session.set_rest(False)
        with provider.open() as fresh:
            self.assertTrue(fresh.adopt_rest())
            fresh.set_rest(False)
            for device in (camera, mic, speaker):
                device.open.assert_called_once()
            fresh.latest("camera.rgb")
            self.assertEqual(camera.open.call_count, 2)
