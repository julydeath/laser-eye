"""Day 7: compare every finder against the answer key and pick the winner.

    python -m tools.score --labels data/labels.json results/preds_*.json
    python -m tools.score ... --show yoloe_g2     # also save pictures with hits/misses

Writes results/report.md. Pictures (with --show) go to results/review/<finder>/:
green = correct dot, red X = false dot, amber ring = missed object.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from laser_eye import draw
from laser_eye.scoring import report, score


def review_images(labels: dict, preds: dict, photos: Path, out: Path, radius_frac: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, info in labels["images"].items():
        res = preds["results"].get(name)
        img = cv2.imread(str(photos / name))
        if res is None or img is None:
            continue
        radius = radius_frac * info["width"]
        for q, truth in info["targets"].items():
            pred = sorted(res["points"].get(q, []), key=lambda p: -p[2])
            unmatched = [list(t) for t in truth]
            hits, false = [], []
            for p in pred:
                d = [(p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2 for t in unmatched]
                if d and min(d) <= radius * radius:
                    hits.append(p)
                    unmatched.pop(d.index(min(d)))
                else:
                    false.append(p)
            draw.dots(img, hits, draw.GREEN, q)
            draw.crosses(img, false)
            for t in unmatched:
                cv2.circle(img, (int(t[0]), int(t[1])), int(radius), draw.AMBER, 3)
        cv2.imwrite(str(out / name), draw.fit(img, 1800))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--photos", default="data/photos")
    ap.add_argument("--radius", type=float, default=0.015, help="hit radius as a fraction of image width")
    ap.add_argument("--min-score", type=float, default=0.0, help="ignore dots below this confidence")
    ap.add_argument("--show", default="", help="finder key to draw review pictures for, e.g. yoloe_g2")
    args = ap.parse_args()

    labels = json.loads(Path(args.labels).read_text())
    per_finder = {}
    loaded = {}
    for path in args.preds:
        preds = json.loads(Path(path).read_text())
        key = f"{preds['finder']}_g{preds.get('grid', 1)}"
        loaded[key] = preds
        per_finder[key] = score(labels, preds, args.radius, args.min_score)

    text = report(per_finder)
    print(text)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "report.md").write_text(text + "\n")
    if args.show:
        review_images(labels, loaded[args.show], Path(args.photos), out / "review" / args.show, args.radius)
        print(f"Review pictures in results/review/{args.show}/")


if __name__ == "__main__":
    main()
