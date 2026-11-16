"""Score finder predictions against hand-clicked ground truth.

labels.json (written by tools/label.py):
{
  "images": {
    "room_001.jpg": {
      "width": 4000, "height": 2250,
      "targets": {"bottle cap": [[x, y], ...], "car keys": [[x, y]], "tv remote": []}
    }
  }
}
An empty list means "checked: not in this photo". Any dot there is a false dot.

predictions file (written by tools/bakeoff.py):
{"finder": "yoloe", "grid": 2,
 "results": {"room_001.jpg": {"ms": 812.4, "points": {"bottle cap": [[x, y, score], ...]}}}}

A predicted dot is a hit when it is within `radius` of a not-yet-matched
ground-truth point (radius = fraction of image width; default 1.5%, about
58 px on a 3840 px frame, roughly a bottle cap from a 2.7 m ceiling).
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field


@dataclass
class Tally:
    tp: int = 0  # dots on a real object
    fp: int = 0  # dots on nothing (false dots)
    fn: int = 0  # objects with no dot (misses)
    questions: int = 0  # (image, query) pairs asked
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def false_dots_per_20(self) -> float:
        return 20.0 * self.fp / self.questions if self.questions else 0.0

    @property
    def median_ms(self) -> float:
        return statistics.median(self.latencies_ms) if self.latencies_ms else 0.0


def match(pred: list[list[float]], truth: list[list[float]], radius: float, min_score: float = 0.0) -> tuple[int, int, int]:
    """Greedy one-to-one matching, most confident prediction first. Returns (tp, fp, fn)."""
    pred = sorted((p for p in pred if (p[2] if len(p) > 2 else 1.0) >= min_score), key=lambda p: -(p[2] if len(p) > 2 else 1.0))
    unmatched = list(truth)
    tp = fp = 0
    r2 = radius * radius
    for p in pred:
        best_i, best_d = -1, r2
        for i, t in enumerate(unmatched):
            d = (p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2
            if d <= best_d:
                best_i, best_d = i, d
        if best_i >= 0:
            tp += 1
            unmatched.pop(best_i)
        else:
            fp += 1
    return tp, fp, len(unmatched)


def score(labels: dict, predictions: dict, radius_frac: float = 0.015, min_score: float = 0.0) -> dict[str, Tally]:
    """Return a Tally per query plus an 'ALL' tally."""
    tallies: dict[str, Tally] = {"ALL": Tally()}
    results = predictions.get("results", {})
    for img_name, info in labels["images"].items():
        if img_name not in results:
            continue
        radius = radius_frac * info["width"]
        res = results[img_name]
        for query, truth in info["targets"].items():
            pred = res.get("points", {}).get(query, [])
            tp, fp, fn = match(pred, truth, radius, min_score)
            for key in ("ALL", query):
                t = tallies.setdefault(key, Tally())
                t.tp += tp
                t.fp += fp
                t.fn += fn
                t.questions += 1
        if "ms" in res:
            tallies["ALL"].latencies_ms.append(float(res["ms"]))
    return tallies


def report(per_finder: dict[str, dict[str, Tally]]) -> str:
    """Markdown tables: overall leaderboard, then per-query recall."""
    lines = [
        "## Leaderboard",
        "",
        "| Finder | Recall (found) | Precision | False dots per 20 questions | Median time per photo | Gate 0 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    ranked = sorted(per_finder.items(), key=lambda kv: -kv[1]["ALL"].f1)
    for name, t in ranked:
        a = t["ALL"]
        gate = "PASS" if a.recall >= 0.9 and a.false_dots_per_20 <= 1.0 else "fail"
        lines.append(
            f"| {name} | {a.recall:.0%} | {a.precision:.0%} | {a.false_dots_per_20:.1f} | {a.median_ms / 1000:.1f} s | {gate} |"
        )
    queries = sorted({q for t in per_finder.values() for q in t if q != "ALL"})
    if queries:
        lines += ["", "## Recall per thing", "", "| Thing | " + " | ".join(n for n, _ in ranked) + " |",
                  "| --- |" + " --- |" * len(ranked)]
        for q in queries:
            cells = []
            for _, t in ranked:
                x = t.get(q)
                if not x:
                    cells.append("-")
                elif x.tp + x.fn == 0:
                    cells.append(f"nothing to find, {x.fp} false")
                else:
                    cells.append(f"{x.recall:.0%} ({x.tp}/{x.tp + x.fn}), {x.fp} false")
            lines.append(f"| {q} | " + " | ".join(cells) + " |")
    lines += ["", "Gate 0 = finds at least 90% of things and at most 1 false dot per 20 questions."]
    return "\n".join(lines)
