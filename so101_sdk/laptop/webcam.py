"""Keep a webcam open and serve its most recent frame."""

from collections.abc import Iterator
from contextlib import contextmanager
import sys
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np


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
    def __init__(self, device: int | None = None) -> None:
        self.device = device
        self.lock = Lock()
        self.latest = None
        self.error = "camera is not open"
        self.opened = False

    @contextmanager
    def open(self) -> Iterator["Camera"]:
        if self.opened:
            raise ValueError("camera already has a session owner")
        linux = sys.platform.startswith("linux")
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2 if linux else cv2.CAP_ANY
        device = default_webcam() if self.device is None else self.device
        capture = cv2.VideoCapture(device, backend)
        self.opened = True
        stop, first_frame = Event(), Event()

        def read_frames() -> None:
            try:
                while not stop.is_set():
                    if not linux:
                        ok, frame = capture.read()
                    else:
                        ready, _ = cv2.VideoCapture.waitAny([capture], timeoutNs=250_000_000)
                        if not ready:
                            continue
                        ok, frame = capture.retrieve()
                    if not ok:
                        raise RuntimeError("camera stopped delivering frames")
                    with self.lock:
                        self.latest = (monotonic(), frame)
                    first_frame.set()
            except Exception as exc:
                with self.lock:
                    self.latest = None
                    self.error = str(exc)
                first_frame.set()

        worker = Thread(target=read_frames, name="webcam")
        try:
            if not capture.isOpened():
                raise RuntimeError(f"cannot open webcam {device}")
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
            capture.release()
            self.opened = False
            with self.lock:
                self.latest = None
                self.error = f"webcam {device} is unavailable"

    def latest_frame(self) -> tuple[float, np.ndarray]:
        """Return the capture time and shared BGR frame. Consumers must treat it as read-only."""
        with self.lock:
            if self.latest is None:
                raise RuntimeError(self.error)
            timestamp, frame = self.latest
        if monotonic() - timestamp > 3:
            raise RuntimeError("no recent webcam frame")
        return timestamp, frame
