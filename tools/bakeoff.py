"""Day 4-6: run one finder over every labelled photo and save its dots.

Run each finder where it fits (see docs/PHASE0.md):
  Mac:        python -m tools.bakeoff --finder yoloe --grid 1
              python -m tools.bakeoff --finder yoloe --grid 2
              python -m tools.bakeoff --finder moondream          (Moondream cloud)
  Kaggle GPU: python -m tools.bakeoff --finder sam3
              python -m tools.bakeoff --finder gdino --grid 2

Output: results/preds_<finder>_g<grid>.json, then score with tools/score.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from laser_eye.finders import make_finder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finder", required=True, choices=["yoloe", "moondream", "sam3", "gdino"])
    ap.add_argument("--grid", type=int, default=1, help="split each photo into grid x grid tiles (2 or 3 helps tiny things)")
    ap.add_argument("--photos", default="data/photos")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (quick check)")
    ap.add_argument("--debug", action="store_true", help="print raw model answers (moondream)")
    args = ap.parse_args()

    labels = json.loads(Path(args.labels).read_text())
    kwargs = {"debug": True} if (args.debug and args.finder == "moondream") else {}
    finder = make_finder(args.finder, **kwargs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"preds_{args.finder}_g{args.grid}.json"
    preds = json.loads(out_path.read_text()) if out_path.exists() else {"finder": args.finder, "grid": args.grid, "results": {}}

    names = sorted(labels["images"])
    if args.limit:
        names = names[: args.limit]
    for i, name in enumerate(names, 1):
        if name in preds["results"]:
            continue  # resume after an interrupted run
        queries = list(labels["images"][name]["targets"])
        img = cv2.imread(str(Path(args.photos) / name))
        if img is None or not queries:
            continue
        try:
            points, ms = finder.timed_find(img, queries, grid=args.grid)
        except Exception as e:  # keep going; one bad call should not kill a 50-photo run
            print(f"[{i}/{len(names)}] {name}: ERROR {e}")
            time.sleep(2)
            continue
        preds["results"][name] = {"ms": round(ms, 1), "points": {q: [[round(x, 1), round(y, 1), round(s, 3)] for x, y, s in pts] for q, pts in points.items()}}
        found = sum(len(v) for v in points.values())
        print(f"[{i}/{len(names)}] {name}: {found} dots, {ms / 1000:.1f} s")
        out_path.write_text(json.dumps(preds))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
