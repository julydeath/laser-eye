"""Look closer: check every dot by zooming in on it before trusting it.

The first pass (whole photo, plus tiles on big photos) proposes dots. Each dot
is then checked by searching again, closer: crop the full-resolution photo
around the dot and ask the model to find the same thing in the crop.

    zoom level 1: crop ~1/4 of the photo around the dot -> found again on the spot? keep it
    zoom level 2: crop ~1/8 (twice as close)            -> found again on the spot? keep it
    not found again at either level                     -> drop the dot (shown as a grey X)

Why it works: in the zoomed crop the object covers many more of the model's
pixels, so a real keyring still looks like keys, while a smudge that only
looked like keys at a distance does not. The crop is plain (no markers drawn
on it): an earlier version circled the spot and asked "what is this?", and the
model described the circle ("a hole") instead of the object.

This is software zoom: it uses pixels the photo already has. It needs no moving
parts and works on any spot. Optical zoom (the phone's 3x/10x lens) comes later.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

LEVELS = (0.25, 0.125)  # crop size as a share of the photo's longer side
MIN_CROP = 384  # px: never crop smaller than this, or the model loses context
NEAR = 0.15  # found again within this share of the crop size from the dot = same object


@dataclass
class Hit:
    x: float
    y: float
    target: str
    status: str  # "confirmed" | "rejected"
    level: int = 0  # zoom level that decided it
    trail: list[str] = field(default_factory=list)  # what happened at each level, for the review


def auto_grid(width: int, height: int, tile_px: int = 1500, max_grid: int = 3) -> int:
    """How many tiles per side are worth it: only when the photo has detail to spare.

    A 4000 px phone photo -> 3x3 tiles of ~1500 px; a 1080 px photo -> 1 (tiles of a
    small photo add no detail, they only give the model more chances to imagine things).
    """
    return int(min(max_grid, max(1, round(max(width, height) / tile_px))))


def crop_around(image: np.ndarray, x: float, y: float, share: float, box: float = 0.0):
    """Square crop centred on (x, y) where possible: (crop, x0, y0).

    Big enough for the object's box (if known) with room around it, never under MIN_CROP.
    """
    h, w = image.shape[:2]
    size = int(min(max(w, h), max(MIN_CROP, share * max(w, h), 2.5 * box)))
    x0 = int(min(max(0, x - size / 2), max(0, w - size)))
    y0 = int(min(max(0, y - size / 2), max(0, h - size)))
    return image[y0:y0 + size, x0:x0 + size], x0, y0


def check(finder, image: np.ndarray, x: float, y: float, target: str, box: float = 0.0, levels=LEVELS) -> Hit:
    """Zoom in on one dot and search again; keep it only if the model finds the thing there again."""
    hit = Hit(x, y, target, "rejected")
    for level, share in enumerate(levels, start=1):
        crop, x0, y0 = crop_around(image, x, y, share, box)
        size = crop.shape[1]
        again = finder.find(crop, [target], grid=1).get(target, [])
        near = [(px + x0, py + y0) for px, py, *_ in again
                if (px + x0 - x) ** 2 + (py + y0 - y) ** 2 <= (NEAR * size + box / 2) ** 2]
        hit.level = level
        if near:
            # Found again on the spot: confirmed, and the closer look gives a more exact position.
            nx, ny = min(near, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
            hit.x, hit.y, hit.status = nx, ny, "confirmed"
            hit.trail.append(f"zoom {level}: found again")
            return hit
        hit.trail.append(f"zoom {level}: {'not found' if not again else f'{len(again)} found elsewhere in crop'}")
    return hit


def look_closer(finder, image: np.ndarray, found: dict[str, list], levels=LEVELS, workers: int = 4) -> list[Hit]:
    """Check every dot from a first pass. Returns all dots, each marked confirmed or rejected.

    `found` items are (x, y, score) or (x, y, score, box_w, box_h).
    """
    jobs = [(q, p) for q, pts in found.items() for p in pts]

    def run(job):
        q, p = job
        box = max(p[3], p[4]) if len(p) >= 5 else 0.0
        return check(finder, image, p[0], p[1], q, box, levels)

    with ThreadPoolExecutor(max(1, min(workers, len(jobs) or 1))) as pool:
        hits = list(pool.map(run, jobs))
    # Two confirmed dots of the same thing that closed in on one spot: keep one.
    radius = 0.01 * max(image.shape[:2])
    kept: list[Hit] = []
    for h in sorted(hits, key=lambda h: h.status != "confirmed"):
        if h.status == "confirmed" and any(
            k.status == "confirmed" and k.target == h.target and (k.x - h.x) ** 2 + (k.y - h.y) ** 2 <= radius ** 2
            for k in kept
        ):
            continue
        kept.append(h)
    return kept


def accepted(hits: list[Hit]) -> dict[str, list[tuple[float, float, float]]]:
    """The dots that survived, grouped by what they are."""
    out: dict[str, list[tuple[float, float, float]]] = {}
    for h in hits:
        if h.status == "confirmed":
            out.setdefault(h.target, []).append((h.x, h.y, 1.0))
    return out
