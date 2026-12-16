"""Teach it my things: find YOUR objects after being shown a few examples.

Why this exists: a general vision model (Moondream) knows "phone" and "wallet"
as words, but on Manoj's desk it swapped his phone and wallet and missed his
car-key fob and both coin cells. So instead of asking a model to recognise
words, we show it the actual things once, then look for things that look the same.

How a search works:
1. Proposals. FastSAM (a small "segment anything" model) boxes every
   object-like region in the photo without knowing what anything is. It runs on
   the whole frame and on tiles, so a 40-pixel coin cell still gets a box.
2. Fingerprints. An image model (DINOv2, or a stand-in until it is installed)
   turns each box's crop into a list of numbers. Crops that look alike get
   similar numbers.
3. Matching. Each box is compared with every taught example AND with
   "background" examples: random boxes from the teaching photos that are none
   of your things. A box goes to whichever it resembles most. So your phone and
   wallet compete for each box instead of both claiming it, and keyboard keys
   lose to the background.

Taught examples live in data/things/ (git-ignored: they are crops of your photos).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import cv2
import numpy as np

from .geometry import tiles
from .zoom import auto_grid

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in full-resolution pixels
BACKGROUND = "_background"


# ---------------------------------------------------------------- box helpers

def photo_id(image: np.ndarray) -> str:
    """A short fingerprint of a photo, so we know when the same photo comes back."""
    h = hashlib.sha1(str(image.shape).encode())
    h.update(np.ascontiguousarray(image[::7, ::7]).tobytes())
    return h.hexdigest()[:16]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center_inside(outer: Sequence[float], inner: Sequence[float]) -> bool:
    cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    """Same object, or one is part of the other: real overlap, or either centre inside the other."""
    return iou(a, b) > 0.05 or center_inside(a, b) or center_inside(b, a)


def clean_boxes(boxes: Sequence[Box], width: int, height: int, min_side: float = 10, max_area: float = 0.3,
                max_aspect: float = 12, same: float = 0.85) -> list[Box]:
    """Drop boxes that can't be a small thing, and near-duplicates (first one wins).

    Too small (a few pixels of noise), too big (a whole table or wall), or too thin
    (a table edge, a cable) are dropped. Boxes that are almost the same box
    (from the full frame and a tile) are merged.
    """
    kept: list[Box] = []
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        if min(w, h) < min_side or w * h > max_area * width * height or max(w, h) > max_aspect * min(w, h):
            continue
        if any(iou(b, k) >= same for k in kept):
            continue
        kept.append(tuple(float(v) for v in b))
    return kept


def crop(image: np.ndarray, box: Sequence[float], pad: float = 0.12) -> np.ndarray:
    """The box plus a little margin around it (a bit of context helps recognition)."""
    h, w = image.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    px, py = max(4.0, pad * bw), max(4.0, pad * bh)
    x0, y0 = int(max(0, box[0] - px)), int(max(0, box[1] - py))
    x1, y1 = int(min(w, box[2] + px)), int(min(h, box[3] + py))
    return image[y0:y1, x0:x1]


def square(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Fit into a size x size grey square without stretching (a knife must stay knife-shaped)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 114, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


# ---------------------------------------------------------------- models

def _device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Proposer(Protocol):
    def __call__(self, image: np.ndarray) -> list[Box]: ...


class FastSamProposer:
    """Boxes around everything that looks like an object (no names)."""

    def __init__(self, weights: str = "FastSAM-s.pt", imgsz: int = 1024, conf: float = 0.25):
        from ultralytics import FastSAM
        self.model, self.imgsz, self.conf, self.device = FastSAM(weights), imgsz, conf, _device()

    def __call__(self, image: np.ndarray) -> list[Box]:
        h, w = image.shape[:2]
        grid = auto_grid(w, h)
        jobs = [(0, 0, w, h)] + (tiles(w, h, grid) if grid > 1 else [])
        boxes: list[Box] = []
        for k, (x0, y0, x1, y1) in enumerate(jobs):
            r = self.model(image[y0:y1, x0:x1], imgsz=self.imgsz, conf=self.conf, iou=0.7,
                           retina_masks=False, verbose=False, device=self.device)[0]
            if r.boxes is None:
                continue
            for b in r.boxes.xyxy.cpu().numpy():
                bx = (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)
                # A box touching a tile's inner edge is an object cut in half; the full frame sees it whole.
                cut = k > 0 and ((x0 > 0 and bx[0] <= x0 + 2) or (y0 > 0 and bx[1] <= y0 + 2)
                                 or (x1 < w and bx[2] >= x1 - 2) or (y1 < h and bx[3] >= y1 - 2))
                if not cut:
                    boxes.append(bx)
        return clean_boxes(boxes, w, h)


class Embedder(Protocol):
    name: str
    threshold: float  # a sensible starting "this is a match" similarity for this model

    def embed(self, crops: list[np.ndarray]) -> np.ndarray: ...


class _TorchEmbedder:
    name, threshold, size = "?", 0.5, 224
    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def _features(self, batch):  # -> torch tensor (n, d)
        raise NotImplementedError

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        import torch
        out = []
        for i in range(0, len(crops), 64):
            arr = np.stack([square(c, self.size)[:, :, ::-1] for c in crops[i:i + 64]]).astype(np.float32) / 255.0
            arr = (arr - self.MEAN) / self.STD
            batch = torch.from_numpy(arr.transpose(0, 3, 1, 2).astype(np.float32)).to(self.device)
            with torch.no_grad():
                f = self._features(batch).float()
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)


class DinoEmbedder(_TorchEmbedder):
    """DINOv2-small: trained to tell apart fine visual details, good at "same object" matching."""
    name, threshold = "dinov2-small", 0.45

    def __init__(self):
        from transformers import AutoModel
        self.device = _device()
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(self.device).eval()

    def _features(self, batch):
        import torch
        tokens = self.model(pixel_values=batch).last_hidden_state
        return torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=1)  # overall look + average of details


class ConvNextEmbedder(_TorchEmbedder):
    """Stand-in until DINOv2 is installed: a standard ImageNet model that ships with torchvision."""
    name, threshold = "convnext-tiny", 0.55

    def __init__(self):
        import torchvision
        self.device = _device()
        m = torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = __import__("torch").nn.Identity()  # keep the 768 features, drop the 1000 class scores
        self.model = m.to(self.device).eval()

    def _features(self, batch):
        return self.model(batch)


def make_embedder() -> Embedder:
    try:
        import transformers  # noqa: F401
    except ImportError:
        return ConvNextEmbedder()
    return DinoEmbedder()


# ---------------------------------------------------------------- taught examples on disk

def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not s or s == BACKGROUND.strip("_"):
        raise ValueError(f"Can't use {name!r} as a name")
    return s


class ThingStore:
    """data/things/<name>/meta.json + one JPEG crop per example; data/things/_background/ the same."""

    def __init__(self, root: str | Path = "data/things"):
        self.root = Path(root)

    def _dir(self, name: str) -> Path:
        return self.root / (BACKGROUND if name == BACKGROUND else slug(name))

    def _meta(self, name: str) -> dict:
        p = self._dir(name) / "meta.json"
        return json.loads(p.read_text()) if p.exists() else {"name": name, "examples": []}

    def _save(self, name: str, meta: dict) -> None:
        d = self._dir(name)
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(meta, indent=1))

    def names(self) -> list[str]:
        if not self.root.exists():
            return []
        out = []
        for d in sorted(self.root.iterdir()):
            if d.is_dir() and d.name != BACKGROUND and (d / "meta.json").exists():
                meta = json.loads((d / "meta.json").read_text())
                if meta["examples"]:
                    out.append(meta["name"])
        return out

    def find_name(self, text: str) -> str | None:
        """Match what was typed to a taught name: 'car keys', 'my car keys', 'Car Keys' all work."""
        t = re.sub(r"^(my|the|a|an)\s+", "", text.strip().lower())
        for n in self.names():
            if t in (n.lower(), n.lower().rstrip("s"), n.lower() + "s") or t.rstrip("s") == n.lower().rstrip("s"):
                return n
        return None

    def examples(self, name: str) -> list[dict]:
        d = self._dir(name)
        return [{**e, "path": str(d / e["file"])} for e in self._meta(name)["examples"]]

    def add(self, name: str, image: np.ndarray, box: Sequence[float], photo: str) -> dict:
        meta = self._meta(name)
        meta["name"] = meta.get("name") or name
        ex = {"id": uuid.uuid4().hex[:10], "photo": photo, "box": [round(float(v), 1) for v in box],
              "added": time.strftime("%Y-%m-%d %H:%M")}
        ex["file"] = ex["id"] + ".jpg"
        self._dir(name).mkdir(parents=True, exist_ok=True)
        c = crop(image, box)
        if max(c.shape[:2]) > 512:  # keep files small; the models look at 224 px anyway
            s = 512 / max(c.shape[:2])
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(self._dir(name) / ex["file"]), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta["examples"].append(ex)
        self._save(name, meta)
        return {**ex, "path": str(self._dir(name) / ex["file"])}

    def remove(self, name: str, ids: set[str]) -> int:
        meta = self._meta(name)
        keep = [e for e in meta["examples"] if e["id"] not in ids]
        for e in meta["examples"]:
            if e["id"] in ids:
                (self._dir(name) / e["file"]).unlink(missing_ok=True)
        removed = len(meta["examples"]) - len(keep)
        meta["examples"] = keep
        self._save(name, meta)
        return removed

    def forget(self, name: str) -> int:
        return self.remove(name, {e["id"] for e in self._meta(name)["examples"]})


# ---------------------------------------------------------------- teaching and finding

@dataclass
class Hit:
    name: str
    box: Box
    score: float
    note: str = ""  # for near-misses: why it was not accepted

    @property
    def xy(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


class ThingFinder:
    def __init__(self, store: ThingStore | None = None, proposer: Proposer | None = None,
                 embedder: Embedder | None = None, threshold: float | None = None, n_background: int = 150):
        self.store = store or ThingStore()
        self._proposer, self._embedder = proposer, embedder
        self._threshold = threshold
        self.n_background = n_background
        self.lock = threading.RLock()
        self._photos: OrderedDict[str, tuple[list[Box], np.ndarray]] = OrderedDict()  # recent photos
        self._vecs: dict[str, np.ndarray] = {}  # example file -> fingerprint
        self.timing: dict[str, float] = {}

    # Models load on first use: starting the playground stays quick.
    @property
    def proposer(self) -> Proposer:
        if self._proposer is None:
            self._proposer = FastSamProposer()
        return self._proposer

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = make_embedder()
        return self._embedder

    @property
    def threshold(self) -> float:
        return self._threshold if self._threshold is not None else self.embedder.threshold

    def analyse(self, image: np.ndarray) -> tuple[str, list[Box], np.ndarray]:
        """Proposals + fingerprints for a photo; remembered, so a second question on it is fast."""
        pid = photo_id(image)
        if pid not in self._photos:
            t0 = time.perf_counter()
            boxes = self.proposer(image)
            t1 = time.perf_counter()
            vecs = self.embedder.embed([crop(image, b) for b in boxes]) if boxes else np.zeros((0, 1), np.float32)
            self.timing = {"proposals_s": round(t1 - t0, 1), "fingerprints_s": round(time.perf_counter() - t1, 1),
                           "boxes": len(boxes)}
            self._photos[pid] = (boxes, vecs)
            while len(self._photos) > 4:
                self._photos.popitem(last=False)
        else:
            self.timing = {"cached": True, "boxes": len(self._photos[pid][0])}
        self._photos.move_to_end(pid)
        return pid, *self._photos[pid]

    def _example_vecs(self, examples: list[dict]) -> np.ndarray:
        missing = [e for e in examples if e["path"] not in self._vecs]
        if missing:
            imgs = [cv2.imread(e["path"]) for e in missing]
            for e, v in zip(missing, self.embedder.embed(imgs)):
                self._vecs[e["path"]] = v
        return np.stack([self._vecs[e["path"]] for e in examples]) if examples else np.zeros((0, 1), np.float32)

    def teach(self, image: np.ndarray, box: Sequence[float], name: str) -> dict:
        """Save one example of `name`, and collect background examples from the same photo."""
        with self.lock:
            pid, boxes, vecs = self.analyse(image)
            ex = self.store.add(name, image, box, pid)
            # Background boxes from an earlier teach on this photo may sit on this new thing: remove them.
            bg = self.store.examples(BACKGROUND)
            self.store.remove(BACKGROUND, {e["id"] for e in bg if e["photo"] == pid and overlaps(e["box"], box)})
            # Add background: random boxes from this photo that are not on any taught thing here.
            taught_here = [e["box"] for n in self.store.names() for e in self.store.examples(n) if e["photo"] == pid]
            have = sum(e["photo"] == pid for e in self.store.examples(BACKGROUND))
            free = [b for b in boxes if not any(overlaps(b, t) for t in taught_here)]
            for b in random.Random(pid).sample(free, max(0, min(len(free), self.n_background - have))):
                self.store.add(BACKGROUND, image, b, pid)
            # Background from OTHER photos may show this same thing (it wasn't taught there): remove look-alikes.
            purged = self._purge_lookalikes(name)
            return {"name": name, "examples": len(self.store.examples(name)), "purged_background": purged,
                    "background": len(self.store.examples(BACKGROUND))}

    def _purge_lookalikes(self, name: str) -> int:
        bg = self.store.examples(BACKGROUND)
        mine = self.store.examples(name)
        if not bg or not mine:
            return 0
        sim = self._example_vecs(bg) @ self._example_vecs(mine).T
        too_close = sim.max(1) >= self.threshold + 0.2
        return self.store.remove(BACKGROUND, {e["id"] for e, c in zip(bg, too_close) if c})

    def find(self, image: np.ndarray, names: list[str], threshold: float | None = None) -> dict:
        """For each taught name: accepted hits (best first) and a few near-misses (to explain/tune)."""
        thr = self.threshold if threshold is None else threshold
        with self.lock:
            taught = self.store.names()
            _, boxes, vecs = self.analyse(image)
            if not taught or not boxes:
                return {n: {"hits": [], "near": []} for n in names}
            # Similarity of every box to every thing (best over that thing's examples), and to the background.
            scores = np.full((len(boxes), len(taught)), -1.0)
            for j, n in enumerate(taught):
                scores[:, j] = (vecs @ self._example_vecs(self.store.examples(n)).T).max(1)
            bg = self.store.examples(BACKGROUND)
            bgv = self._example_vecs(bg) if bg else None
            bg_score = (vecs @ bgv.T).max(1) if bg else np.full(len(boxes), -1.0)
            # A thing that resembles clutter (a plain dark box, a white stick) needs a stricter cut-off:
            # at least a little above how much it already resembles background clutter.
            cutoff = {}
            for n in taught:
                c = thr
                if bgv is not None and len(bgv) >= 3:
                    cross = np.sort((self._example_vecs(self.store.examples(n)) @ bgv.T).max(0))
                    c = max(thr, float(cross[-3]) + 0.02)
                cutoff[n] = c
        best = scores.argmax(1)
        out = {}
        for n in names:
            if n not in taught:
                out[n] = {"hits": [], "near": []}
                continue
            j = taught.index(n)
            order = np.argsort(-scores[:, j])
            hits: list[Hit] = []
            near: list[Hit] = []
            for i in order:
                s = float(scores[i, j])
                if s < cutoff[n] - 0.15 and len(near) >= 3:
                    break
                if best[i] != j:
                    note = f"looks more like {taught[best[i]]} ({scores[i, best[i]]:.2f})"
                elif bg_score[i] >= s:
                    note = f"looks more like background ({bg_score[i]:.2f})"
                elif s < cutoff[n]:
                    note = f"below cut-off {cutoff[n]:.2f}"
                else:
                    if not any(overlaps(boxes[i], h.box) for h in hits):  # one hit per object, not per part
                        hits.append(Hit(n, boxes[i], s))
                    continue
                if len(near) < 3 and not any(overlaps(boxes[i], h.box) for h in hits + near):
                    near.append(Hit(n, boxes[i], s, note))
            out[n] = {"hits": hits, "near": near, "cutoff": round(cutoff[n], 3)}
        return out
