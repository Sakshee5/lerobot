"""Check transition timing with simulated serial delays and motor feedback."""

import unittest
from unittest.mock import Mock, patch

from so101_sdk.backends import parking
from so101_sdk.backends.simulation import Simulation
from so101_sdk.motions import JOINTS, NEUTRAL, Pose
from so101_sdk.playback import MOTION_HZ


class TransitionTimingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 0.
        self.robot = Mock()
        self.robot.bus.sync_read.side_effect = lambda register, **_: dict.fromkeys(
            JOINTS, int(register == "Torque_Enable")
        )
        timer = patch.object(parking, "time")
        self.addCleanup(timer.stop)
        self.timer = timer.start()
        self.timer.monotonic.side_effect = lambda: self.now
        self.timer.sleep.side_effect = self.advance

    def advance(self, seconds: float) -> None:
        self.assertGreaterEqual(seconds, 0.)
        self.now += seconds

    def run_transition(self, startup: bool, delays: list[float]) -> list[tuple[float, Pose]]:
        backend = Simulation()
        start = NEUTRAL.offset(0, -6, 12, 0, 0)
        backend.move(start)
        commands = []
        move = backend.move

        def send(pose: Pose) -> None:
            commands.append((self.now, pose))
            move(pose)
            self.advance(delays[(len(commands) - 1) % len(delays)])

        with patch.object(backend, "move", side_effect=send):
            parking._transition(self.robot, backend, NEUTRAL, "test", startup=startup)
        return commands

    def test_io_time_is_included_in_each_period_and_feedback_still_checked(self) -> None:
        for startup in (True, False):
            with self.subTest(startup=startup):
                self.now = 0.
                self.robot.bus.sync_read.reset_mock()
                commands = self.run_transition(startup, [.002, .005, .008])
                end = next(i for i, (_, pose) in enumerate(commands) if pose == NEUTRAL)
                self.assertAlmostEqual(commands[end][0], 1., delta=1 / MOTION_HZ)
                for i, (stamp, pose) in enumerate(commands[:end]):
                    self.assertAlmostEqual(stamp, i / MOTION_HZ)
                    self.assertEqual(pose, commands[0][1].blend(NEUTRAL, stamp))
                # Every moving sample plus five independent settled samples reads status and torque.
                self.assertEqual(self.robot.bus.sync_read.call_count, 2 * (end + 1 + 5))

    def test_late_write_cannot_cause_a_catchup_burst_or_jump(self) -> None:
        commands = self.run_transition(False, [.002] * 20 + [.08])
        for (before, a), (after, b) in zip(commands, commands[1:]):
            self.assertGreaterEqual(after - before, 1 / MOTION_HZ - 1e-9)
            self.assertLessEqual(a.distance(b), 18 * min(.03, after - before) + 1e-9)

    def test_safety_pacing_stops_at_two_degrees_of_lead(self) -> None:
        for lag in (1.3, 1.9, 2., 2.5):
            step, _ = parking._pace(.1, lag, 1.)
            self.assertLessEqual(step * 18, max(0., 2 - lag))
        with self.assertRaisesRegex(RuntimeError, "stopped tracking"):
            parking._tracking_lag(NEUTRAL, NEUTRAL.offset(0, 0, 5.1, 0, 0))
