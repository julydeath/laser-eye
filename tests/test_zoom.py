"""Look-closer logic, with a fake model (no network)."""

import numpy as np

from laser_eye import zoom
from laser_eye.finders import Finder


def test_auto_grid_only_tiles_big_photos():
    assert zoom.auto_grid(810, 1080) == 1
    assert zoom.auto_grid(4000, 3000) == 3
    assert zoom.auto_grid(3000, 2250) == 2
    assert zoom.auto_grid(12000, 9000) == 3  # capped


def test_crop_stays_inside_photo():
    img = np.zeros((3000, 4000, 3), np.uint8)
    for x, y in [(10, 10), (3990, 2990), (2000, 1500)]:
        crop, x0, y0 = zoom.crop_around(img, x, y, 0.25)
        assert crop.shape[:2] == (1000, 1000)
        assert x0 <= x <= x0 + 1000 and y0 <= y <= y0 + 1000


def test_crop_grows_for_big_boxes():
    img = np.zeros((3000, 4000, 3), np.uint8)
    crop, *_ = zoom.crop_around(img, 2000, 1500, 0.125, box=800)
    assert crop.shape[:2] == (2000, 2000)  # 2.5 x the box, not 1/8 of the photo


class FakeFinder(Finder):
    """Knows where things really are (photo pixels); answers for any crop."""

    def __init__(self, truth, offsets):
        self.truth = truth  # {target: [(x, y)]}
        self.offsets = offsets  # crop shape -> (x0, y0), filled in by the test

    def _find_one(self, image, queries):
        x0, y0 = self.offsets[image.shape[:2]]
        h, w = image.shape[:2]
        return {q: [(x - x0, y - y0, 1.0) for x, y in self.truth.get(q, [])
                    if x0 <= x < x0 + w and y0 <= y < y0 + h] for q in queries}


def test_check_keeps_real_dots_and_drops_imagined_ones():
    img = np.zeros((4000, 4000, 3), np.uint8)
    finder = FakeFinder({"car keys": [(1010, 990)]}, {})
    # Every crop in this test is centred, so its offset follows from its size.
    finder.offsets = {(s, s): (c - s // 2, c - s // 2) for s in (384, 500, 1000) for c in (1000,)}
    real = zoom.check(finder, img, 1000, 1000, "car keys")
    assert real.status == "confirmed" and real.level == 1
    assert (real.x, real.y) == (1010, 990)  # the closer look refines the position

    finder.offsets = {(s, s): (3000 - s // 2, 3000 - s // 2) for s in (500, 1000)}
    fake = zoom.check(finder, img, 3000, 3000, "car keys")
    assert fake.status == "rejected" and fake.level == 2 and len(fake.trail) == 2
