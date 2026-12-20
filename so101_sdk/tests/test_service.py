"""Check provider lifetimes through the standalone transport without real devices."""

import unittest
from threading import Thread
from unittest.mock import MagicMock

import numpy as np
from behavior_adapter import RobotServer, connect

from so101_sdk import Arm
from so101_sdk.adapter import ArmProvider, LaptopProvider
from so101_sdk.laptop import Laptop


class ServiceTests(unittest.TestCase):
    """Exercise the two providers with independent controller connections."""

    def test_remote_pause_disconnect_and_reopen(self) -> None:
        """Keep resting devices closed across reconnects and cancel motion on session exit."""
        arm = Arm(lambda: 0.0)
        camera = MagicMock()
        camera.latest_frame.return_value = (1.0, np.zeros((3, 4, 3), dtype=np.uint8))
        laptop = Laptop(camera=camera)
        providers = [ArmProvider(arm), LaptopProvider(laptop)]
        with RobotServer("so101", providers, 0, config="laptop") as service:
            worker = Thread(target=service.serve_forever, args=(0.01,))
            worker.start()
            try:
                motion, peripherals = connect("so101", service.server_address[1], config="laptop")
                camera.open.assert_not_called()
                with motion.open() as body, peripherals.open() as devices:
                    with self.assertRaisesRegex(RuntimeError, "already open"), motion.open():
                        self.fail()
                    self.assertEqual(devices.latest("camera.rgb")[1].shape, (3, 4, 3))
                    body.set_rest(True)
                    devices.set_rest(True)
                    camera.open.return_value.__exit__.assert_called_once()
                with motion.open() as body, peripherals.open() as devices:
                    self.assertTrue(body.adopt_rest())
                    self.assertTrue(devices.adopt_rest())
                    with self.assertRaisesRegex(RuntimeError, "resting"):
                        devices.latest("camera.rgb")
                    devices.set_rest(False)
                    body.set_rest(False)
                    devices.latest("camera.rgb")
                    self.assertEqual(camera.open.call_count, 2)
                    body.start("sway", {})
                    self.assertIsNotNone(arm.active)
                self.assertIsNone(arm.active)
                self.assertEqual(camera.open.return_value.__exit__.call_count, 2)
            finally:
                service.shutdown()
                worker.join()
