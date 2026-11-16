""""Last seen" memory: answers "where are my keys?" when they are hidden now.

A background loop photographs the room every few minutes, looks for the
watchlist, and logs every sighting here (SQLite, a single local file).
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Sighting:
    label: str
    x: float
    y: float
    score: float
    seen_at: float  # unix time
    frame_path: str

    def when(self) -> str:
        return time.strftime("%H:%M", time.localtime(self.seen_at))


class Memory:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS sightings ("
            "label TEXT, x REAL, y REAL, score REAL, seen_at REAL, frame_path TEXT)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS by_label ON sightings(label, seen_at)")
        self.db.commit()

    def log(self, label: str, points: list[tuple[float, float, float]], frame_path: str = "", now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.db.executemany(
            "INSERT INTO sightings VALUES (?, ?, ?, ?, ?, ?)",
            [(label, x, y, s, now, frame_path) for x, y, s in points],
        )
        self.db.commit()

    def last_seen(self, label: str) -> list[Sighting]:
        """All sightings of `label` from its most recent snapshot (could be several objects)."""
        row = self.db.execute("SELECT MAX(seen_at) FROM sightings WHERE label = ?", (label,)).fetchone()
        if not row or row[0] is None:
            return []
        rows = self.db.execute(
            "SELECT label, x, y, score, seen_at, frame_path FROM sightings WHERE label = ? AND seen_at = ?",
            (label, row[0]),
        ).fetchall()
        return [Sighting(*r) for r in rows]
