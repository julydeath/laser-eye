"""Get frames from the S22 Ultra.

Phase 0 uses the free "IP Webcam" Android app. It serves:
  /shot.jpg  - one full-resolution photo (what the finders use)
  /video     - an MJPEG stream (for the live preview)
Phone and Mac must be on the same Wi-Fi.

In the IP Webcam app, set: video resolution to the highest 16:9 option,
focus mode "fixed/infinity" if available, and keep zoom at 1x. The plan's
calibration rules depend on a fixed zoom.
"""

from __future__ import annotations

import urllib.request

import cv2
import numpy as np


class PhoneCamera:
    def __init__(self, base_url: str, timeout: float = 10.0):
        if not base_url:
            raise ValueError(
                "No camera URL. Set LASER_EYE_CAMERA_URL in .env, e.g. http://192.168.1.23:8080"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def photo(self) -> np.ndarray:
        """One full-resolution BGR photo."""
        data = urllib.request.urlopen(self.base_url + "/shot.jpg", timeout=self.timeout).read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("The phone sent something that is not a photo. Is IP Webcam running?")
        return img


class FileCamera:
    """Stand-in camera that cycles through image files (for testing without the phone)."""

    def __init__(self, paths: list[str]):
        if not paths:
            raise ValueError("FileCamera needs at least one image path")
        self.paths = paths
        self.i = 0

    def photo(self) -> np.ndarray:
        path = self.paths[self.i % len(self.paths)]
        self.i += 1
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Could not read {path}")
        return img
