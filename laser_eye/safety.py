"""No-aim zones: never put a dot near someone's head.

Phase 0 has no laser, so this only decides which dots are allowed. Building it
now means the rule is already tested when the real laser arrives in Phase 1.
"""

from __future__ import annotations

from .geometry import inside

HEAD_FRACTION = 0.30  # top 30% of a person box is treated as the head zone
MARGIN = 0.15  # widen the zone by 15% of the box size on every side


def head_zones(person_boxes: list[tuple[float, float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    zones = []
    for x1, y1, x2, y2, _score in person_boxes:
        w, h = x2 - x1, y2 - y1
        zones.append((x1 - MARGIN * w, y1 - MARGIN * h, x2 + MARGIN * w, y1 + HEAD_FRACTION * h + MARGIN * h))
    return zones


def split_allowed(points, zones):
    """Return (allowed, blocked) points."""
    allowed, blocked = [], []
    for p in points:
        (blocked if any(inside(p[0], p[1], z) for z in zones) else allowed).append(p)
    return allowed, blocked
