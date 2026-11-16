"""Tests for everything that does not need a model, a camera or the internet."""

import json
import time

import numpy as np
import pytest

from laser_eye.commands import parse
from laser_eye.finders import Finder
from laser_eye.geometry import merge_points, tiles, to_pixels, touches_cut_edge
from laser_eye.memory import Memory
from laser_eye.safety import head_zones, split_allowed
from laser_eye.scoring import match, report, score


# ---------- geometry ----------

def test_tiles_cover_frame_with_overlap():
    w, h = 3840, 2160
    ts = tiles(w, h, 2, overlap=0.2)
    assert len(ts) == 4
    assert min(t[0] for t in ts) == 0 and min(t[1] for t in ts) == 0
    assert max(t[2] for t in ts) == w and max(t[3] for t in ts) == h
    # neighbouring tiles overlap
    left, right = ts[0], ts[1]
    assert right[0] < left[2]


def test_single_tile_is_whole_frame():
    assert tiles(100, 50, 1) == [(0, 0, 100, 50)]


def test_merge_points_keeps_best_of_duplicates():
    pts = [(100, 100, 0.5), (103, 101, 0.9), (400, 400, 0.3)]
    kept = merge_points(pts, radius=10)
    assert (103, 101, 0.9) in kept and (400, 400, 0.3) in kept and len(kept) == 2


def test_to_pixels_handles_both_formats():
    assert to_pixels(0.5, 0.25, 1000, 800) == (500, 200)
    assert to_pixels(500, 200, 1000, 800) == (500, 200)


class FakeFinder(Finder):
    """Finds a 'cap' wherever the image is bright, in crop coordinates."""

    def _find_one(self, image, queries):
        ys, xs = np.where(image[:, :, 0] > 200)
        pts = [(float(x), float(y), 1.0) for x, y in zip(xs, ys)]
        return {q: pts for q in queries}


class BoxFinder(Finder):
    """Sees one big object covering the middle of whatever it is shown, plus nothing else."""

    def _find_one(self, image, queries):
        h, w = image.shape[:2]
        return {q: [(w / 2, h / 2, 0.9, w * 0.9, h * 0.9)] for q in queries}


def test_cut_objects_from_tiles_are_dropped():
    img = np.zeros((400, 800, 3), np.uint8)
    found = BoxFinder().find(img, ["bus"], grid=2)
    # Every tile sees a "bus" touching its inner edges; only the full-frame one survives.
    assert found["bus"] == [(400.0, 200.0, 0.9)]


def test_touches_cut_edge():
    tile = (300, 0, 800, 400)  # a right-hand tile; its left edge x=300 is a cut
    assert touches_cut_edge((320, 100, 0.9, 50, 20), tile, 800, 400)
    assert not touches_cut_edge((500, 100, 0.9, 50, 20), tile, 800, 400)
    assert not touches_cut_edge((780, 100, 0.9, 50, 20), tile, 800, 400)  # frame edge, not a cut


def test_tiling_maps_points_back_to_full_frame():
    img = np.zeros((200, 400, 3), np.uint8)
    img[150, 350] = 255  # one bright pixel in the bottom-right tile
    found = FakeFinder().find(img, ["cap"], grid=2)
    assert found["cap"] == [(350.0, 150.0, 1.0)]


# ---------- scoring ----------

def test_match_counts_hits_false_dots_and_misses():
    truth = [[100, 100], [300, 300]]
    pred = [[102, 99, 0.9], [800, 800, 0.8]]  # one hit, one false dot
    assert match(pred, truth, radius=10) == (1, 1, 1)


def test_one_object_cannot_be_claimed_twice():
    assert match([[100, 100, 0.9], [101, 100, 0.8]], [[100, 100]], radius=10) == (1, 1, 0)


def test_dot_on_missing_thing_is_false_dot():
    assert match([[5, 5, 0.9]], [], radius=10) == (0, 1, 0)


def test_min_score_drops_weak_dots():
    assert match([[100, 100, 0.2]], [[100, 100]], radius=10, min_score=0.5) == (0, 0, 1)


def test_score_and_report():
    labels = {"images": {"a.jpg": {"width": 1000, "height": 500, "targets": {"keys": [[100, 100]], "wallet": []}}}}
    preds = {"finder": "x", "results": {"a.jpg": {"ms": 500, "points": {"keys": [[101, 101, 0.9]], "wallet": []}}}}
    t = score(labels, preds)
    assert t["ALL"].recall == 1.0 and t["ALL"].fp == 0 and t["ALL"].questions == 2
    text = report({"x_g1": t})
    assert "PASS" in text and "keys" in text


# ---------- commands ----------

@pytest.mark.parametrize(
    "sentence, action, target, every",
    [
        ("Where are my car keys?", "find", "car keys", False),
        ("where is the tv remote", "find", "tv remote", False),
        ("Hey Laser Eye, find my wallet please", "find", "wallet", False),
        ("Show me every bottle cap", "find", "bottle cap", True),
        ("show me all the bottle caps", "find", "bottle caps", True),
        ("How many bottle caps are there?", "count", "bottle caps", True),
        ("I can't find my phone", "find", "phone", False),
        ("point at the water bottle", "find", "water bottle", False),
    ],
)
def test_parse(sentence, action, target, every):
    c = parse(sentence)
    assert (c.action, c.target, c.every) == (action, target, every)


def test_parse_unknown():
    assert parse("what's the weather").action == "unknown"


# ---------- memory ----------

def test_memory_returns_latest_snapshot(tmp_path):
    m = Memory(tmp_path / "m.sqlite")
    m.log("car keys", [(10, 10, 0.9)], now=1000)
    m.log("car keys", [(50, 60, 0.8)], now=2000)
    hits = m.last_seen("car keys")
    assert [(h.x, h.y) for h in hits] == [(50, 60)]
    assert m.last_seen("wallet") == []


# ---------- safety ----------

def test_head_zone_blocks_dots_near_heads_only():
    person = [(100, 100, 200, 400, 0.9)]  # standing person, head near the top
    allowed, blocked = split_allowed([(150, 120, 1.0), (150, 380, 1.0)], head_zones(person))
    assert blocked == [(150, 120, 1.0)] and allowed == [(150, 380, 1.0)]
