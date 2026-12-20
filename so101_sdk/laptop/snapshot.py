"""Encode the exact BGR frame supplied by the caller."""
from base64 import b64encode

import cv2
import numpy as np


class Snapshot:
    def __init__(self, frame: np.ndarray, *, timestamp: float) -> None:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("Expected a nonempty uint8 BGR frame")
        height, width = frame.shape[:2]
        scale = min(1, 640 / width, 480 / height)
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))))
        ok, data = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        self.result = {"mime_type": "image/png", "aspect": width / height,
                       "data_base64": b64encode(data).decode("ascii")}
        self.result["timestamp"] = timestamp

    def poll(self) -> dict:
        return {"status": "completed", "result": self.result}

    def cancel(self) -> None:
        pass  # Already complete.
