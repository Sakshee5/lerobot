"""Keep a webcam open and serve its most recent frame."""

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np


logger = logging.getLogger(__name__)
_FRAME_TIMEOUT_S = 1.0


def default_webcam() -> int:
    """Match the DirectShow index used by OpenCV, even after USB devices change order."""
    if sys.platform != "win32":
        return 0
    from cv2_enumerate_cameras import enumerate_cameras

    candidates = []
    for camera in enumerate_cameras(cv2.CAP_DSHOW):
        name = camera.name.casefold()
        if any(tag in name for tag in ("realsense", "depth", "infrared", "virtual")) or "ir" in name.split():
            continue
        if any(tag in name for tag in ("integrated", "built-in", "built in", "internal")):
            return camera.index
        candidates.append(camera.index)
    if candidates:
        return candidates[0]
    raise RuntimeError("No webcam found. Specify a webcam index with Camera(device=...).")


class Camera:
    def __init__(
        self, device: int | str | None = None, *, recover: bool = False, resolution: tuple[int, int] | None = None,
    ) -> None:
        self.device = device
        self.recover = recover
        self.resolution = resolution
        self.lock = Lock()
        self.latest: tuple[float, np.ndarray] | None = None
        self.error = "camera is not open"
        self.opened = False
        self.recovering = False

    def _stream(self, device: int | str, stop: Event, first_frame: Event) -> None:
        """Keep every open, read and release on the same thread."""
        linux = sys.platform.startswith("linux")
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2 if linux else cv2.CAP_ANY
        capture = cv2.VideoCapture(device, backend)
        try:
            if not capture.isOpened():
                raise OSError(f"cannot open webcam {device}")
            if linux and self.recover:
                # Compressed frames substantially reduce USB traffic on the wrist camera.
                if not capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")):
                    logger.info("Webcam %s does not support MJPEG, using its default format", device)
            if self.resolution:
                width, height = self.resolution
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                actual = (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if actual != self.resolution:
                    logger.warning("Webcam %s selected %s instead of %s", device, actual, self.resolution)
            deadline = monotonic() + 4
            while not stop.is_set():
                if linux:
                    ready, _ = cv2.VideoCapture.waitAny([capture], timeoutNs=250_000_000)
                    if not ready:
                        if self.recover and monotonic() >= deadline:
                            raise TimeoutError("no new webcam frame")
                        continue
                    ok, frame = capture.retrieve()
                else:
                    ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    raise OSError("camera stopped delivering frames")
                stamp = monotonic()
                deadline = stamp + _FRAME_TIMEOUT_S
                with self.lock:
                    restored = self.recovering
                    self.recovering = False
                    self.latest = (stamp, frame)
                first_frame.set()
                if restored:
                    logger.warning("Webcam %s resumed with a fresh frame", device)
        finally:
            capture.release()

    def _read_frames(self, device: int | str, stop: Event, first_frame: Event) -> None:
        delay = 0.25
        while not stop.is_set():
            try:
                self._stream(device, stop, first_frame)
                return
            except Exception as exc:
                # A missing device on first open is still a deployment error.
                retry = self.recover and first_frame.is_set() and isinstance(exc, (cv2.error, OSError))
                with self.lock:
                    if self.latest is not None:
                        delay = 0.25
                    self.latest = None
                    self.recovering = retry
                    self.error = str(exc)
                if not retry:
                    first_frame.set()
                    return
                logger.warning("Webcam %s: %s. Reopening in %.2fs", device, exc, delay)
                if stop.wait(delay):
                    return
                delay = min(4, 2 * delay)

    @contextmanager
    def open(self) -> Iterator["Camera"]:
        if self.opened:
            raise ValueError("camera already has a session owner")
        device = default_webcam() if self.device is None else self.device
        self.opened = True
        stop, first_frame = Event(), Event()
        worker = Thread(target=self._read_frames, args=(device, stop, first_frame), name="webcam")
        try:
            worker.start()
            if not first_frame.wait(5):
                raise RuntimeError(f"no frame from webcam {device}")
            if self.latest is None:
                raise RuntimeError(self.error)
            yield self
        finally:
            stop.set()
            if worker.ident is not None:
                worker.join()
            with self.lock:
                self.latest = None
                self.recovering = False
                self.error = f"webcam {device} is unavailable"
            self.opened = False

    def latest_frame(self) -> tuple[float, np.ndarray]:
        """Return the capture time and shared BGR frame. Consumers must treat it as read-only."""
        with self.lock:
            if self.recovering:
                raise BlockingIOError("camera reconnecting")
            if self.latest is None:
                raise RuntimeError(self.error)
            timestamp, frame = self.latest
        age = monotonic() - timestamp
        if self.recover and age >= _FRAME_TIMEOUT_S:
            raise BlockingIOError("waiting for a fresh webcam frame")
        if age > 3:
            raise RuntimeError("no recent webcam frame")
        return timestamp, frame
