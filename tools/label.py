"""Day 3: click where each thing really is. This is the answer key.

For every photo and every thing in data/queries.txt, a window opens:
  left click   = add a point on the centre of one object
  right click  = undo last point
  n or Enter   = done with this thing (no clicks = "not in this photo")
  s            = skip this thing (not labelled, not scored)
  q            = save and quit (run again later to continue)

    python -m tools.label --photos data/photos --labels data/labels.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"images": {}}


def save(path: Path, labels: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1))


def label_one(img, title: str, max_w: int = 1500, max_h: int = 900):
    """Show the photo scaled to the screen; return clicked points in full-res pixels, or a key."""
    h, w = img.shape[:2]
    s = min(1.0, max_w / w, max_h / h)
    shown = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img.copy()
    pts: list[list[float]] = []

    def redraw():
        canvas = shown.copy()
        for x, y in pts:
            cv2.circle(canvas, (int(x * s), int(y * s)), 7, (60, 220, 60), 2)
        cv2.putText(canvas, f"{title}   [{len(pts)}]  n=next s=skip q=quit", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(canvas, f"{title}   [{len(pts)}]  n=next s=skip q=quit", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.imshow("label", canvas)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append([round(x / s, 1), round(y / s, 1)])
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()
            redraw()

    cv2.namedWindow("label")
    cv2.setMouseCallback("label", on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k in (ord("n"), 13, 10):
            return pts
        if k == ord("s"):
            return "skip"
        if k == ord("q"):
            return "quit"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", default="data/photos")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--queries", default="data/queries.txt")
    args = ap.parse_args()

    queries = [q.strip() for q in Path(args.queries).read_text().splitlines() if q.strip() and not q.startswith("#")]
    labels_path = Path(args.labels)
    labels = load(labels_path)
    photos = sorted(Path(args.photos).glob("*.jpg"))
    print(f"{len(photos)} photos, {len(queries)} things each.")

    for photo in photos:
        img = cv2.imread(str(photo))
        if img is None:
            continue
        entry = labels["images"].setdefault(photo.name, {"width": img.shape[1], "height": img.shape[0], "targets": {}})
        for q in queries:
            if q in entry["targets"]:
                continue  # already labelled
            res = label_one(img, f"{photo.name}: {q}")
            if res == "quit":
                save(labels_path, labels)
                cv2.destroyAllWindows()
                print("Saved. Run again to continue.")
                return
            if res != "skip":
                entry["targets"][q] = res
            save(labels_path, labels)
    cv2.destroyAllWindows()
    print(f"Done. Labels in {labels_path}")


if __name__ == "__main__":
    main()
