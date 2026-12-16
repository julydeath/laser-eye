"""Small geometry helpers shared by every finder.

A "point" everywhere in Laser Eye is (x, y, score) in full-resolution pixels of
the original frame. Finders that return boxes are reduced to box centres.
"""

from __future__ import annotations

from typing import Iterable, Sequence

Point = tuple[float, float, float]  # x, y, score


def box_center(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def to_pixels(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    """Accept either normalised (0..1) or pixel coordinates and return pixels.

    Some APIs (Moondream) answer in 0..1, others in pixels. Values that are both
    <= 1.0 are treated as normalised. A real pixel point at (0..1, 0..1) is the
    top-left pixel, so the ambiguity costs nothing in practice.
    """
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return x * width, y * height
    return x, y


def tiles(width: int, height: int, grid: int, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Split a frame into grid x grid overlapping tiles: list of (x0, y0, x1, y1).

    Tiny objects (a bottle cap seen from the ceiling) cover only ~20 px of a 4K
    frame. Detectors resize the whole frame to ~640 px, so the cap would shrink
    to ~3 px and vanish. Running on tiles keeps it large enough to see.
    """
    if grid <= 1:
        return [(0, 0, width, height)]
    tw = width / (grid - (grid - 1) * overlap)
    th = height / (grid - (grid - 1) * overlap)
    sx = tw * (1 - overlap)
    sy = th * (1 - overlap)
    out = []
    for r in range(grid):
        for c in range(grid):
            x0 = int(round(c * sx))
            y0 = int(round(r * sy))
            x1 = min(width, int(round(x0 + tw)))
            y1 = min(height, int(round(y0 + th)))
            out.append((x0, y0, x1, y1))
    return out


def merge_points(points: Iterable[Point], radius: float) -> list[Point]:
    """Merge points closer than `radius` (duplicates from overlapping tiles).

    Keeps the highest-score point of each cluster. Greedy, highest score first.
    """
    kept: list[Point] = []
    for p in sorted(points, key=lambda q: q[2], reverse=True):
        if all((p[0] - k[0]) ** 2 + (p[1] - k[1]) ** 2 > radius * radius for k in kept):
            kept.append(p)
    return kept


def dedupe(points: Iterable[Sequence[float]], radius: float, presorted: bool = False, keep_size: bool = False) -> list:
    """Merge duplicates from the full frame and overlapping tiles.

    Points may carry a box size: (x, y, score[, w, h]). Points are taken in
    order (highest score first unless `presorted`); a point is dropped if it is
    within `radius` of a kept point, or inside a kept point's box.
    Returns plain (x, y, score) points, or the kept items unchanged with `keep_size`.
    """
    kept: list[Sequence[float]] = []
    ordered = points if presorted else sorted(points, key=lambda q: q[2], reverse=True)
    for p in ordered:
        dup = False
        for k in kept:
            if (p[0] - k[0]) ** 2 + (p[1] - k[1]) ** 2 <= radius * radius:
                dup = True
            elif len(k) >= 5 and abs(p[0] - k[0]) <= k[3] / 2 and abs(p[1] - k[1]) <= k[4] / 2:
                dup = True
            if dup:
                break
        if not dup:
            kept.append(p)
    if keep_size:
        return [tuple(float(v) for v in k) for k in kept]
    return [(float(k[0]), float(k[1]), float(k[2])) for k in kept]


def touches_cut_edge(p: Sequence[float], tile: tuple[int, int, int, int], width: int, height: int, margin: float = 2.0) -> bool:
    """True if a detection's box touches a tile edge that is not the frame edge.

    Such an object was cut in half by the tile; the full-frame pass or a
    neighbouring tile sees it whole, so the cut half is dropped.
    """
    if len(p) < 5:
        return False
    x0, y0, x1, y1 = tile
    left, right = p[0] - p[3] / 2, p[0] + p[3] / 2
    top, bottom = p[1] - p[4] / 2, p[1] + p[4] / 2
    return (
        (x0 > 0 and left <= x0 + margin)
        or (y0 > 0 and top <= y0 + margin)
        or (x1 < width and right >= x1 - margin)
        or (y1 < height and bottom >= y1 - margin)
    )


def inside(x: float, y: float, box: Sequence[float]) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2
