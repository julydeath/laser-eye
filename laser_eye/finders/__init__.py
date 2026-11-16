"""Finders: "given a photo and some names, where are those things?"

Every finder returns, for each query, a list of points (x, y, score) in
full-resolution pixels. That one shared output is what lets the bake-off compare
very different models fairly, and lets the live box swap models freely.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from ..geometry import Point, dedupe, tiles, touches_cut_edge


class Finder(ABC):
    name: str = "finder"

    @abstractmethod
    def _find_one(self, image: np.ndarray, queries: list[str]) -> dict[str, list[tuple]]:
        """Run on one (possibly cropped) BGR image, coordinates relative to it.

        Each item is (x, y, score) or, for finders that see boxes, (x, y, score, w, h).
        """

    def find(self, image: np.ndarray, queries: list[str], grid: int = 1) -> dict[str, list[Point]]:
        """Run on the whole frame; with grid > 1 also on grid x grid tiles (finds tiny things).

        Tile results are merged with the full-frame results: objects cut by a
        tile edge are dropped (the full frame sees them whole) and duplicates
        are merged. Always returns plain (x, y, score) points.
        """
        h, w = image.shape[:2]
        full = self._find_one(image, queries)
        tiled: dict[str, list[tuple]] = {q: [] for q in queries}
        if grid > 1:
            for tile in tiles(w, h, grid):
                x0, y0, x1, y1 = tile
                for q, pts in self._find_one(image[y0:y1, x0:x1], queries).items():
                    for p in pts:
                        shifted = (p[0] + x0, p[1] + y0, *p[2:])
                        if not touches_cut_edge(shifted, tile, w, h):
                            tiled.setdefault(q, []).append(shifted)
        radius = 0.01 * max(w, h)
        out: dict[str, list[Point]] = {}
        for q in set(queries) | set(full) | set(tiled):
            # Full-frame answers win (they see big objects whole); tiles only add what the full frame missed.
            by_score = lambda pts: sorted(pts, key=lambda p: p[2], reverse=True)
            out[q] = dedupe(by_score(full.get(q, [])) + by_score(tiled.get(q, [])), radius, presorted=True)
        return out

    def timed_find(self, image: np.ndarray, queries: list[str], grid: int = 1):
        t0 = time.perf_counter()
        out = self.find(image, queries, grid=grid)
        return out, (time.perf_counter() - t0) * 1000.0


def make_finder(name: str, **kwargs) -> Finder:
    """Build a finder by name. Imports lazily so each machine only needs its own deps."""
    if name == "yoloe":
        from .yoloe import YoloeFinder
        return YoloeFinder(**kwargs)
    if name == "moondream":
        from .moondream_cf import MoondreamFinder
        return MoondreamFinder(**kwargs)
    if name == "sam3":
        from .sam3_hf import Sam3Finder
        return Sam3Finder(**kwargs)
    if name == "gdino":
        from .gdino_hf import GroundingDinoFinder
        return GroundingDinoFinder(**kwargs)
    raise ValueError(f"Unknown finder '{name}'. Choose: yoloe, moondream, sam3, gdino")
