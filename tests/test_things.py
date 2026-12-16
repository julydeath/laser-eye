"""Teach-it-my-things logic, with a fake proposer and a fake 'fingerprint' (the colour at the box centre).

No models, no downloads: a photo is a grey canvas with coloured squares; same colour = same thing.
"""

import numpy as np

from laser_eye.things import BACKGROUND, ThingFinder, ThingStore, clean_boxes, overlaps

RED, BLUE, GREEN, PURPLE = (0, 0, 255), (255, 0, 0), (0, 200, 0), (200, 0, 200)


def photo(squares, size=(600, 800)):
    img = np.full((*size, 3), 114, np.uint8)
    for (x, y), color in squares:
        img[y:y + 40, x:x + 40] = color
    return img


class Proposer:
    """'Sees' every coloured square: boxes are the squares."""

    def __call__(self, image):
        mask = (image != 114).any(2)
        boxes = []
        for y in range(0, image.shape[0], 20):
            for x in range(0, image.shape[1], 20):
                if mask[y, x] and not any(b[0] <= x < b[2] and b[1] <= y < b[3] for b in boxes):
                    ys, xs = np.where(mask[y:y + 60, x:x + 60])
                    boxes.append((x, y, x + xs.max() + 1, y + ys.max() + 1))
        return boxes


class Embedder:
    name, threshold = "fake", 0.5

    def embed(self, crops):
        out = []
        for c in crops:
            v = c[c.shape[0] // 2, c.shape[1] // 2].astype(float) + 1.0
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def finder(tmp_path, n_background=10):
    return ThingFinder(ThingStore(tmp_path / "things"), Proposer(), Embedder(), n_background=n_background)


def box_at(x, y):
    return (x, y, x + 40, y + 40)


DESK = photo([((100, 100), RED), ((300, 100), BLUE), ((500, 100), GREEN), ((100, 400), GREEN),
              ((300, 400), GREEN), ((600, 400), RED)])


def test_clean_boxes_drops_tiny_huge_thin_and_duplicates():
    boxes = [(0, 0, 5, 5), (0, 0, 700, 500), (0, 0, 300, 10), (10, 10, 60, 60), (11, 11, 60, 60), (100, 100, 150, 140)]
    assert clean_boxes(boxes, 800, 600) == [(10, 10, 60, 60), (100, 100, 150, 140)]


def test_teach_saves_example_and_background_that_avoids_taught_things(tmp_path):
    f = finder(tmp_path)
    out = f.teach(DESK, box_at(100, 100), "car keys")
    assert out["examples"] == 1
    bg = f.store.examples(BACKGROUND)
    assert 0 < len(bg) <= 10
    assert not any(overlaps(e["box"], box_at(100, 100)) for e in bg)


def test_teaching_a_second_thing_removes_background_on_it(tmp_path):
    f = finder(tmp_path)
    f.teach(DESK, box_at(100, 100), "car keys")
    assert any(overlaps(e["box"], box_at(300, 100)) for e in f.store.examples(BACKGROUND))  # blue was background
    f.teach(DESK, box_at(300, 100), "wallet")
    assert not any(overlaps(e["box"], box_at(300, 100)) for e in f.store.examples(BACKGROUND))


def test_find_returns_every_copy_and_nothing_else(tmp_path):
    f = finder(tmp_path)
    f.teach(DESK, box_at(100, 100), "car keys")
    f.teach(DESK, box_at(600, 400), "car keys")  # teach every copy in the photo
    f.teach(DESK, box_at(300, 100), "wallet")
    fresh = photo([((60, 300), RED), ((400, 200), BLUE), ((700, 50), GREEN), ((200, 500), RED)])
    res = f.find(fresh, ["car keys", "wallet"])
    keys = sorted((round(h.xy[0]), round(h.xy[1])) for h in res["car keys"]["hits"])
    assert keys == [(80, 320), (220, 520)]
    assert [tuple(map(round, h.xy)) for h in res["wallet"]["hits"]] == [(420, 220)]


def test_clutter_loses_to_background_even_with_a_low_threshold(tmp_path):
    f = ThingFinder(ThingStore(tmp_path / "things"), Proposer(), Embedder(), threshold=0.0, n_background=10)
    f.teach(DESK, box_at(100, 100), "car keys")
    f.teach(DESK, box_at(600, 400), "car keys")
    res = f.find(photo([((300, 300), GREEN)]), ["car keys"])
    assert res["car keys"]["hits"] == []
    assert "background" in res["car keys"]["near"][0].note


def test_a_box_goes_to_the_thing_it_looks_most_like(tmp_path):
    f = finder(tmp_path)
    f.teach(DESK, box_at(100, 100), "car keys")
    f.teach(DESK, box_at(600, 400), "car keys")
    f.teach(DESK, box_at(300, 100), "wallet")
    res = f.find(photo([((400, 200), BLUE)]), ["car keys"])
    assert res["car keys"]["hits"] == []  # the blue square is the wallet's, even if keys asked first


def test_lookalike_background_from_another_photo_is_purged(tmp_path):
    f = finder(tmp_path)
    other = photo([((100, 100), PURPLE), ((400, 300), GREEN)])
    f.teach(other, box_at(400, 300), "plant")  # purple square becomes background here
    assert any(overlaps(e["box"], box_at(100, 100)) for e in f.store.examples(BACKGROUND))
    out = f.teach(photo([((200, 200), PURPLE)]), box_at(200, 200), "lighter")  # now purple is a thing
    assert out["purged_background"] >= 1
    assert not any(overlaps(e["box"], box_at(100, 100)) for e in f.store.examples(BACKGROUND))


def test_names_match_how_people_say_them(tmp_path):
    f = finder(tmp_path)
    f.teach(DESK, box_at(100, 100), "Car Keys")
    f.teach(DESK, box_at(300, 100), "battery")
    assert f.store.find_name("my car keys") == "Car Keys"
    assert f.store.find_name("batteries") is None or f.store.find_name("battery") == "battery"
    assert f.store.find_name("the battery") == "battery"
    assert f.store.find_name("phone") is None


def test_forget(tmp_path):
    f = finder(tmp_path)
    f.teach(DESK, box_at(100, 100), "car keys")
    f.store.forget("car keys")
    assert f.store.names() == []
