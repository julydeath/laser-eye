"""YOLOE-26: real-time "find anything you name". Runs on the Mac.

Docs: https://docs.ultralytics.com/models/yoloe
The first set_classes() call downloads a ~254 MB text encoder (needs internet once).
"""

from __future__ import annotations

import numpy as np

from ..geometry import box_center
from . import Finder


def best_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class YoloeFinder(Finder):
    name = "yoloe"

    def __init__(self, weights: str = "yoloe-26s-seg.pt", conf: float = 0.15, device: str | None = None, imgsz: int = 1280):
        from ultralytics import YOLOE

        self.model = YOLOE(weights)
        self.conf = conf
        self.device = device or best_device()
        self.imgsz = imgsz
        self._classes: tuple[str, ...] = ()

    def _set_classes(self, queries: list[str]) -> None:
        if tuple(queries) != self._classes:
            self.model.set_classes(list(queries))
            self._classes = tuple(queries)

    def _predict(self, image: np.ndarray):
        try:
            return self.model.predict(image, conf=self.conf, device=self.device, imgsz=self.imgsz, verbose=False)
        except Exception:
            if self.device == "cpu":
                raise
            # Some ops are not supported on Apple's GPU in every torch version.
            self.device = "cpu"
            return self.model.predict(image, conf=self.conf, device="cpu", imgsz=self.imgsz, verbose=False)

    def _find_one(self, image: np.ndarray, queries: list[str]) -> dict[str, list[tuple]]:
        self._set_classes(queries)
        result = self._predict(image)[0]
        out: dict[str, list[tuple]] = {q: [] for q in queries}
        if result.boxes is None:
            return out
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(boxes, confs, clss):
            name = result.names[int(k)]
            if name in out:
                cx, cy = box_center(x1, y1, x2, y2)
                out[name].append((float(cx), float(cy), float(c), float(x2 - x1), float(y2 - y1)))
        return out

    def boxes(self, image: np.ndarray, queries: list[str]) -> dict[str, list[tuple[float, float, float, float, float]]]:
        """Boxes instead of points (used by the safety check to find heads)."""
        self._set_classes(queries)
        result = self._predict(image)[0]
        out: dict[str, list] = {q: [] for q in queries}
        if result.boxes is None:
            return out
        for (x1, y1, x2, y2), c, k in zip(
            result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy().astype(int)
        ):
            name = result.names[int(k)]
            if name in out:
                out[name].append((float(x1), float(y1), float(x2), float(y2), float(c)))
        return out
