"""Day 1-2: build the test photo set from the S22 on the ceiling.

Press Enter to take a full-resolution photo; type q then Enter to stop.
Between photos, move the test objects around (see docs/PHASE0.md, "Photo set").

    python -m tools.capture --out data/photos
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from laser_eye.camera import PhoneCamera
from laser_eye.config import SETTINGS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/photos")
    ap.add_argument("--camera", default=SETTINGS.camera_url, help="IP Webcam URL, default from .env")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cam = PhoneCamera(args.camera)
    n = len(list(out.glob("*.jpg")))
    print(f"{n} photos already in {out}. Enter = take photo, q = quit.")
    while True:
        if input("> ").strip().lower() == "q":
            break
        img = cam.photo()
        n += 1
        path = out / f"room_{n:03d}_{time.strftime('%H%M%S')}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  saved {path.name}  ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
