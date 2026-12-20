"""Offline coverage of SDK device lifetimes and adapter translation."""

import unittest
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from so101_sdk.adapter import LaptopProvider, load_profile
from so101_sdk.laptop import Laptop


class LaptopTests(unittest.TestCase):
    """Exercise the laptop adapter without real peripherals."""

    def test_discovery_and_unrequested_devices_stay_closed(self) -> None:
        """Check lazy opening during discovery and an idle session."""
        with (
            patch("so101_sdk.laptop.Camera.open") as camera,
            patch("so101_sdk.laptop.Microphone.open") as microphone,
            patch("so101_sdk.laptop.Speaker.open") as speaker,
        ):
            _, provider = load_profile("so101/laptop")
            manifest = provider.describe()
            self.assertTrue(manifest["streams"]["audio.input"]["ordered"])
            self.assertTrue(manifest["operations"]["stream_audio"]["drainable"])
            with provider.open() as session:
                with self.assertRaises(ValueError):
                    session.start("play_audio", {})
                with self.assertRaises(ValueError):
                    session.read_since("camera.rgb", None)
            for device in (camera, microphone, speaker):
                device.assert_not_called()

    def test_frame_consumers_share_camera_and_release_it_on_failure(self) -> None:
        """Verify concurrent reads and cleanup after a failed consumer."""
        camera = MagicMock()
        frame = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        camera.latest_frame.return_value = (42.0, frame)
        provider = LaptopProvider(Laptop(camera=camera))
        with self.assertRaisesRegex(RuntimeError, "consumer failed"), provider.open() as session:
            with ThreadPoolExecutor(max_workers=2) as workers:
                frames = list(workers.map(session.latest, ["camera.rgb"] * 4))
            self.assertTrue(all(data is frame for _, data in frames))
            result = session.start("capture_frame", {}).poll()["result"]
            self.assertEqual(result["timestamp"], 42.0)
            data = np.frombuffer(b64decode(result["data_base64"]), np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(data, cv2.IMREAD_COLOR), frame)
            raise RuntimeError("consumer failed")
        camera.open.assert_called_once_with()
        camera.open.return_value.__exit__.assert_called_once()
        with provider.open() as fresh:
            with self.assertRaises(ValueError):
                session.latest("camera.rgb")
            fresh.latest("camera.rgb")
        self.assertEqual(camera.open.call_count, 2)

    def test_ordered_input_and_streaming_output(self) -> None:
        """Check ordered microphone blocks and the speaker lifecycle."""
        laptop = Laptop()
        provider = LaptopProvider(laptop)
        with (
            patch("so101_sdk.laptop.microphone._driver") as mic,
            patch("so101_sdk.laptop.speaker._driver") as speaker,
        ):
            samples = np.full((960, 1), 0.25, np.float32)

            def receive(**options: Any) -> MagicMock:
                options["callback"](samples, len(samples), None, None)
                return MagicMock()

            mic.return_value.InputStream.side_effect = receive
            with provider.open() as session:
                cursor, blocks = session.read_since("audio.input", None)
                self.assertFalse(blocks)
                receive(**mic.return_value.InputStream.call_args.kwargs)
                self.assertEqual(len(session.read_since("audio.input", cursor)[1]), 1)
                _, block = session.latest("audio.input")
                np.testing.assert_array_equal(block, samples[:, 0])
                stream = session.start("stream_audio", {})
                stream.append(block)
                self.assertEqual(stream.poll()["queued_frames"], len(block))
                stream.flush()
                stream.finish()
                self.assertEqual(stream.poll()["available_frames"], 0)
                stream.cancel()
                playback = session.start("play_audio", {"samples": block})
                self.assertEqual(playback.poll()["status"], "running")
            self.assertEqual(playback.poll()["status"], "cancelled")
            mic.return_value.InputStream.assert_called_once()
            self.assertEqual(speaker.return_value.OutputStream.call_count, 2)
            self.assertEqual(speaker.return_value.OutputStream.return_value.close.call_count, 2)
