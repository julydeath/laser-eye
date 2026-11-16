"""Moondream 3.1 (9B total, 2B active) on Cloudflare Workers AI.

Too big for an 8 GB Mac, so it runs in Cloudflare's free tier.
Uses the `point` task: one call per query, returns a centre point per instance.

Coordinate format is not stated in the Cloudflare schema; Moondream's own API
answers in 0..1, so we accept both (see geometry.to_pixels). Check this on the
first real call: `python -m tools.bakeoff ... --finders moondream --debug`.
"""

from __future__ import annotations

import cv2
import numpy as np

from .. import cloudflare
from ..geometry import Point, to_pixels
from . import Finder


class MoondreamFinder(Finder):
    name = "moondream"

    def __init__(self, max_side: int = 2048, max_objects: int = 150, debug: bool = False):
        self.max_side = max_side  # shrink huge frames before upload
        self.max_objects = max_objects
        self.debug = debug

    def _find_one(self, image: np.ndarray, queries: list[str]) -> dict[str, list[Point]]:
        h, w = image.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image
        sh, sw = small.shape[:2]
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        uri = cloudflare.jpeg_data_uri(jpg.tobytes())

        out: dict[str, list[Point]] = {}
        for q in queries:
            result = cloudflare.run(
                cloudflare.MOONDREAM,
                {"task": "point", "image": uri, "target": q, "max_objects": self.max_objects},
            )
            if self.debug:
                print(f"[moondream] {q!r}: {str(result)[:300]}")
            pts = []
            for p in result.get("points") or []:
                px, py = to_pixels(float(p["x"]), float(p["y"]), sw, sh)
                pts.append((px / scale, py / scale, 1.0))  # point task gives no score
            out[q] = pts
        return out
