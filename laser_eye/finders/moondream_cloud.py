"""Moondream 3 on Moondream's own cloud (free monthly credits).

Too big for an 8 GB Mac, so it runs in the cloud. We first tried Cloudflare
Workers AI, but there `@cf/moondream/moondream3.1-9B-A2B` answers every task
(even a text-only question) with an empty `{}` while other models on the same
account work, so the fault is on their side. Cloudflare is still used for Whisper.

Two skills, one call per query:
  detect (default) - a box per instance (x_min, y_min, x_max, y_max in 0..1). We pass the box
                     size on, so tiling can drop objects cut by a tile edge and merge duplicates.
  point            - a centre point per instance (x, y in 0..1), no size. Check raw answers with
`python -m tools.bakeoff --finder moondream --debug`.

Each call takes ~1-3 s, so tiles and queries are sent at the same time
(at most `max_calls` requests in flight). The free tier answers HTTP 429
"Too Many Requests" when pushed; we then wait and retry (see `_call`).

Setup: create an API key at https://moondream.ai and put it in .env as MOONDREAM_API_KEY.
"""

from __future__ import annotations

import socket
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..config import SETTINGS
from ..geometry import Point, to_pixels
from . import Finder


class MoondreamFinder(Finder):
    name = "moondream"
    workers = 4  # tiles at the same time

    def __init__(self, skill: str = "detect", max_side: int = 2048, max_calls: int = 2, timeout: float = 60.0, debug: bool = False):
        if not SETTINGS.moondream_api_key:
            raise RuntimeError("Set MOONDREAM_API_KEY in .env (free key from https://moondream.ai)")
        import moondream as md  # imported here so the other finders do not need it

        self.model = md.vl(api_key=SETTINGS.moondream_api_key)
        # The moondream client opens connections with no time limit, so one stalled request
        # would hang forever. This sets a limit for every new connection in this program that
        # does not choose its own (ours, e.g. the camera and Cloudflare, all do).
        socket.setdefaulttimeout(timeout)
        self.skill = skill
        self.max_side = max_side  # shrink huge frames before upload; tiles of a 4K photo stay at full detail
        self.calls = threading.Semaphore(max_calls)
        self.retries = 0  # how often the free tier said "too many requests"
        self.debug = debug

    def _to_pil(self, image: np.ndarray):
        from PIL import Image

        h, w = image.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else image
        return Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    def _call(self, fn, *args, tries: int = 6):
        """One API call, with at most `max_calls` in flight.

        Retries (waiting 1, 2, 4... s) on HTTP 429 "too many requests" and on brief
        network drops (broken pipe, reset, timeout). Other HTTP errors fail at once.
        """
        for attempt in range(tries):
            try:
                with self.calls:
                    return fn(*args)
            except urllib.error.HTTPError as e:
                if e.code != 429 or attempt == tries - 1:
                    raise
                wait, why = float(e.headers.get("Retry-After") or 2 ** attempt), "429 too many requests"
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                if attempt == tries - 1:
                    raise
                wait, why = 2 ** attempt, f"network: {getattr(e, 'reason', e)}"
            self.retries += 1
            print(f"  [moondream] {why}; retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)

    def query(self, image: np.ndarray, question: str) -> str:
        """Free-form question about the photo ("what is on the table?"), answered in words."""
        pil = self._to_pil(image)
        answer = self._call(self.model.query, pil, question).get("answer", "")
        if self.debug:
            print(f"[moondream] Q {question[:60]!r}: {str(answer)[:200]}")
        return str(answer).strip()

    def _ask(self, pil, q: str, w: int, h: int) -> list[tuple]:
        """One query on one image -> [(x, y, score, box_w, box_h)] or [(x, y, score)] in its pixels."""
        if self.skill == "detect":
            result = self._call(self.model.detect, pil, q)
            items = [((o["x_min"] + o["x_max"]) / 2 * w, (o["y_min"] + o["y_max"]) / 2 * h, 1.0,
                      (o["x_max"] - o["x_min"]) * w, (o["y_max"] - o["y_min"]) * h) for o in result.get("objects") or []]
        else:
            result = self._call(self.model.point, pil, q)
            items = [(*to_pixels(float(p["x"]), float(p["y"]), w, h), 1.0) for p in result.get("points") or []]
        if self.debug:
            print(f"[moondream] {self.skill} {q!r}: {str(result)[:300]}")
        return items  # Moondream gives no score, so every hit is 1.0

    def _find_one(self, image: np.ndarray, queries: list[str]) -> dict[str, list[Point]]:
        h, w = image.shape[:2]
        pil = self._to_pil(image)
        with ThreadPoolExecutor(max(1, len(queries))) as pool:
            answers = list(pool.map(lambda q: self._ask(pil, q, w, h), queries))
        return dict(zip(queries, answers))
