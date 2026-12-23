"""Verify relative camera aiming and local device selection without opening hardware."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import MagicMock, patch

import numpy as np
import yaml
from behavior_adapter import RobotServer, connect

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider, WristProvider, load_profile
from so101_sdk.adapter.profile import PROFILES
from so101_sdk.laptop import Camera
from so101_sdk.motions import JOINTS, NEUTRAL, WristAim, frames


def point(x: float, y: float = .5) -> dict:
    return {"x": x, "y": y, "aspect": 4 / 3}


class WristTests(unittest.TestCase):
    def test_retarget_blends_velocity_and_brakes_on_reversal(self) -> None:
        now = 0.
        arm = Arm(lambda: now)
        motion = arm.start("look_at", point(1), wrist=WristAim())
        now = .14
        motion.poll()
        middle = arm.backend.read()
        self.assertAlmostEqual(middle.shoulder_pan, 2)
        motion.retarget(point(1))
        self.assertEqual(arm.backend.read(), middle)
        now += .001
        motion.poll()
        speed = (arm.backend.read().shoulder_pan - middle.shoulder_pan) / .001
        self.assertAlmostEqual(speed, 1.5 * 4 / .28, delta=.1)
        motion.retarget(point(0))
        before = arm.backend.read()
        now += .001
        motion.poll()
        self.assertLessEqual(arm.backend.read().distance(before), .001)
        now += .3
        self.assertEqual(motion.poll()["status"], "completed")
        self.assertAlmostEqual(arm.backend.read().shoulder_pan, before.shoulder_pan - 4)
        with self.assertRaises(ValueError):
            motion.retarget(point(1))

    def test_retarget_preserves_checked_endpoint_on_clipping_or_bad_feedback(self) -> None:
        now = 0.
        arm = Arm(lambda: now)
        arm.backend.max_relative_target = .5
        motion = arm.start("look_at", point(1), wrist=WristAim())
        initial = motion.path[0]
        now = .14
        motion.poll()
        self.assertEqual(arm.backend.read().shoulder_pan, .5)
        motion.retarget(point(0))
        self.assertEqual(motion.path[0], initial)
        arm.backend.max_relative_target = None
        now += .02
        motion.poll()
        arm.backend.move(NEUTRAL)
        motion.retarget(point(0))
        self.assertEqual(motion.path[0], initial)
        motion.cancel()

    def test_retarget_respects_the_viewing_limit(self) -> None:
        now = 0.
        arm = Arm(lambda: now)
        arm.backend.move(replace(NEUTRAL, shoulder_pan=31))
        motion = arm.start("look_at", point(1), wrist=WristAim())
        now = .14
        motion.poll()
        with self.assertRaisesRegex(ValueError, "viewing range"):
            motion.retarget(point(1))
        self.assertEqual(motion.path[0][1].shoulder_pan, 35)
        motion.cancel()

    def test_remote_retarget_is_scoped_to_active_wrist_aim_and_checks_input(self) -> None:
        now = 0.
        arm = Arm(lambda: now)
        with RobotServer("so101", [ArmProvider(arm, wrist=WristAim())], 0, config="robot-with-camera") as host:
            worker = Thread(target=host.serve_forever, args=(.01,))
            worker.start()
            try:
                provider, = connect("so101", host.server_address[1], config="robot-with-camera")
                with provider.open() as session:
                    handle = session.start("look_at", point(1))
                    now += .14
                    handle.poll()
                    with self.assertRaises(RuntimeError):
                        handle.retarget(point(2))
                    handle.retarget(point(1))
                    now += .3
                    self.assertEqual(handle.poll()["status"], "completed")
                    self.assertAlmostEqual(arm.backend.read().shoulder_pan, 6)
                    nod = session.start("nod", {})
                    with self.assertRaisesRegex(RuntimeError, "retargetable"):
                        nod.retarget(point(.5))
                    nod.cancel()
            finally:
                host.shutdown()
                worker.join()

    def test_relative_corrections_hold_the_current_pose_and_respect_limits(self) -> None:
        now = 0.
        arm = Arm(lambda: now)
        provider = ArmProvider(arm, wrist=WristAim())
        self.assertNotIn("poll_hz", provider.describe()["operations"]["look_at"])
        with provider.open() as session:
            for pan in (4, 8, 12):
                motion = session.start("look_at", point(1, 0))
                now += .3
                self.assertEqual(motion.poll()["status"], "completed")
                self.assertEqual(arm.backend.read(), NEUTRAL.offset(pan, 0, 0, -pan, 0))
            self.assertEqual(session.start("look_at", point(.5)).path[-1][1], arm.backend.read())
        for start in (replace(NEUTRAL, shoulder_pan=34), replace(NEUTRAL, wrist_flex=54)):
            with self.assertRaisesRegex(ValueError, "viewing range"):
                frames("look_at", start, point(1, 1), WristAim())

    def test_camera_rotation_and_offset(self) -> None:
        aim = WristAim(center_x=.45, center_y=.4)
        pose = replace(NEUTRAL, wrist_roll=90)
        self.assertEqual(aim.correction(pose, point(.45, .4)), pose)
        target = aim.correction(pose, point(.9, .4))
        self.assertAlmostEqual(target.shoulder_pan, 0)
        self.assertLess(target.wrist_flex, pose.wrist_flex)
        self.assertEqual(WristAim(roll_deg=-90).correction(pose, point(1)), replace(pose, shoulder_pan=4))

    def test_physical_roll_and_mount_offset_are_independent(self) -> None:
        aim = WristAim(neutral_roll_deg=-90, neutral_down_deg=15)
        pose = aim.neutral
        self.assertEqual(pose, replace(NEUTRAL, wrist_roll=-90, wrist_flex=44))
        right = aim.correction(pose, point(1))
        self.assertAlmostEqual(right.shoulder_pan, 0)
        self.assertEqual(right.wrist_flex, 48)
        upright = replace(aim, roll_deg=90)
        self.assertEqual(upright.neutral, pose)
        self.assertEqual(upright.correction(pose, point(1)), replace(pose, shoulder_pan=4))
        self.assertEqual(upright.correction(pose, point(.5, 1)), replace(pose, wrist_flex=48))
        self.assertEqual(WristAim().neutral, NEUTRAL)

    def test_greeting_snaps_at_the_measured_bearing_then_returns(self) -> None:
        pose = NEUTRAL.offset(12, 0, 0, -5, 0)
        with self.assertRaisesRegex(ValueError, "Center"):
            frames("greet_image", pose, point(.9), WristAim())
        path = frames("greet_image", pose, point(.5), WristAim())
        self.assertEqual([p.gripper for _, p in path[:-1]], [31, 5, 31, 5])
        for _, p in path[:-1]:
            self.assertEqual(replace(p, gripper=pose.gripper), pose)
        self.assertEqual(path[-1][1], NEUTRAL)

    def test_greeting_and_aiming_use_their_advertised_tolerances(self) -> None:
        aim = WristAim(neutral_roll_deg=-90, roll_deg=90, neutral_down_deg=15)
        ops = ArmProvider(Arm(), wrist=aim).describe()["operations"]
        self.assertEqual(ops["look_at"]["eye_in_hand"]["tolerance"], .04)
        self.assertEqual(ops["greet_image"]["eye_in_hand"]["tolerance"], .10)
        frames("greet_image", aim.neutral, point(.49, .42), aim)
        with self.assertRaisesRegex(ValueError, "Center"):
            frames("greet_image", aim.neutral, point(.49, .38), aim)
        vertical = aim.correction(aim.neutral, point(.49, .27))
        horizontal = aim.correction(aim.neutral, point(.27, .51))
        self.assertEqual(vertical, replace(aim.neutral, wrist_flex=40))
        self.assertEqual(horizontal, replace(aim.neutral, shoulder_pan=-4))

    def test_camera_session_releases_and_rejects_stale_requests(self) -> None:
        camera = MagicMock()
        camera.latest_frame.return_value = (1., np.zeros((3, 4, 3), np.uint8))
        provider = WristProvider(camera)
        with provider.open() as session:
            with self.assertRaises(RuntimeError), provider.open():
                self.fail()
            capture = session.start("capture_frame", {}).poll()
            self.assertEqual(capture["result"]["timestamp"], 1.)
            with self.assertRaises(ValueError):
                session.latest("audio.input")
        camera.open.return_value.__exit__.assert_called_once()
        with self.assertRaises(ValueError):
            session.latest("camera.rgb")

    def test_profile_requires_local_camera_and_reuses_the_follower(self) -> None:
        with TemporaryDirectory() as folder, patch("so101_sdk.adapter.profile.PROFILES", Path(folder)), \
                patch("so101_sdk.adapter.profile.open_hardware") as hardware, \
                patch("so101_sdk.laptop.Camera.open") as camera:
            root = Path(folder) / "so101"
            root.mkdir()
            (root / "robot-with-camera.yaml").write_bytes((PROFILES / "so101/robot-with-camera.yaml").read_bytes())
            arm = {"port": "private-port", "robot_id": "test-id", "park_ticks": dict.fromkeys(JOINTS, 1234)}
            (root / "robot-base.local.yaml").write_text(yaml.safe_dump({"arm": arm}))
            local = root / "robot-with-camera.local.yaml"
            with self.assertRaisesRegex(ValueError, "robot-with-camera.local.yaml"):
                load_profile("so101/robot-with-camera")
            for settings in ({}, {"device": True}, {"device": -1}, {"device": "http://camera"},
                             {"device": 0, "center_y": 2}, {"device": 1, "hfov_deg": 180},
                             {"device": 1, "neutral_roll_deg": -91}, {"device": 1, "neutral_down_deg": 26},
                             {"device": 1, "resolution": [640, 0]}, {"device": 1, "resolution": "1080p"}):
                local.write_text(yaml.safe_dump({"camera": settings}))
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    load_profile("so101/robot-with-camera")
            settings = {"device": "/dev/v4l/by-id/fixture", "center_y": .4, "resolution": [1280, 960]}
            local.write_text(yaml.safe_dump({"camera": settings}))
            motion, wrist = load_profile("so101/robot-with-camera")
            self.assertEqual(wrist.camera.device, settings["device"])
            self.assertTrue(wrist.camera.recover)
            self.assertEqual(wrist.camera.resolution, (1280, 960))
            self.assertEqual(motion.describe()["operations"]["look_at"]["eye_in_hand"]["y"], .4)
            self.assertEqual(motion.describe()["operations"]["look_at"]["poll_hz"], 56)
            manifest = json.dumps([motion.describe(), wrist.describe()])
            for key in ("private-port", "test-id", "fixture", "audio.input"):
                self.assertNotIn(key, manifest)
            hardware.assert_not_called()
            camera.assert_not_called()


class CameraRecoveryTests(unittest.TestCase):
    """Drive Linux capture timeouts and reopen attempts without a USB device."""

    def test_silence_drops_cached_frame_retries_and_publishes_only_new_samples(self) -> None:
        camera = Camera(device="/dev/video4", recover=True)
        old, missing, fresh = MagicMock(), MagicMock(), MagicMock()
        missing.isOpened.return_value = False
        frame = np.zeros((2, 3, 3), np.uint8)
        old.retrieve.return_value = (True, frame)
        fresh.retrieve.return_value = (True, frame + 1)
        freeze, retry, resumed = Event(), Event(), Event()
        now = 10.

        def wait(captures: list, timeoutNs: int) -> tuple:
            nonlocal now
            capture, = captures
            if capture is old and old.retrieve.called:
                freeze.wait(2)
                now += timeoutNs / 1e9
                return False, ()
            if capture is fresh and fresh.retrieve.called:
                resumed.set()
                sleep(.01)
                return False, ()
            return True, (0,)

        with (
            patch("so101_sdk.laptop.webcam.sys.platform", "linux"),
            patch("so101_sdk.laptop.webcam.monotonic", side_effect=lambda: now),
            patch("so101_sdk.laptop.webcam.cv2.VideoCapture", side_effect=[old, missing, fresh]) as capture,
            self.assertLogs("so101_sdk.laptop.webcam", level="WARNING"),
        ):
            capture.waitAny.side_effect = wait
            missing.release.side_effect = retry.set
            with camera.open():
                self.assertIs(camera.latest_frame()[1], frame)
                freeze.set()
                self.assertTrue(retry.wait(2))
                with self.assertRaises(BlockingIOError):
                    camera.latest_frame()
                self.assertTrue(resumed.wait(2))
                stamp, image = camera.latest_frame()
                self.assertGreater(stamp, 10.)
                np.testing.assert_array_equal(image, frame + 1)
            self.assertEqual(capture.call_count, 3)
            self.assertTrue(all(call.args[0] == camera.device for call in capture.call_args_list))
            for device in old, missing, fresh:
                device.release.assert_called_once()
            with self.assertRaises(RuntimeError):
                camera.latest_frame()

    def test_read_failure_can_close_during_retry_and_fixed_camera_still_fails(self) -> None:
        for recover in (True, False):
            camera = Camera(device=0, recover=recover)
            fail = Event()
            with (
                self.subTest(recover=recover),
                patch("so101_sdk.laptop.webcam.sys.platform", "linux"),
                patch("so101_sdk.laptop.webcam.cv2.VideoCapture") as capture,
                patch("so101_sdk.laptop.webcam.logger") as log,
            ):
                device = capture.return_value
                device.retrieve.side_effect = [(True, np.ones((2, 2, 3), np.uint8)), (False, None)]

                def wait_for_failure(*args: object, **kwargs: object) -> tuple:
                    if device.retrieve.called:
                        fail.wait(2)
                    return True, (0,)

                capture.waitAny.side_effect = wait_for_failure
                with camera.open():
                    fail.set()
                    deadline = monotonic() + 1
                    while camera.latest is not None and monotonic() < deadline:
                        sleep(.001)
                    camera_error = BlockingIOError if recover else RuntimeError
                    with self.assertRaises(camera_error):
                        camera.latest_frame()
                self.assertEqual(log.warning.called, recover)
                self.assertEqual(device.set.called, recover)
                capture.assert_called_once()
                device.release.assert_called_once()

    def test_bad_initial_device_is_an_open_error(self) -> None:
        with patch("so101_sdk.laptop.webcam.cv2.VideoCapture") as capture:
            capture.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "cannot open webcam"), Camera(4, recover=True).open():
                self.fail()
            capture.assert_called_once()
            capture.return_value.release.assert_called_once()
