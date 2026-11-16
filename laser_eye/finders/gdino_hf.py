"""Grounding DINO via Hugging Face transformers. Best on a GPU (Kaggle)."""

from __future__ import annotations

import inspect

import numpy as np

from ..geometry import Point, box_center
from . import Finder


class GroundingDinoFinder(Finder):
    name = "gdino"

    def __init__(self, checkpoint: str = "IDEA-Research/grounding-dino-base", threshold: float = 0.3, text_threshold: float = 0.25, device: str | None = None):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).to(self.device).eval()
        self.threshold = threshold
        self.text_threshold = text_threshold

    def _post(self, outputs, inputs, size):
        fn = self.processor.post_process_grounded_object_detection
        kwargs = {"text_threshold": self.text_threshold, "target_sizes": [size]}
        # The argument was renamed from box_threshold to threshold in newer transformers.
        if "box_threshold" in inspect.signature(fn).parameters:
            kwargs["box_threshold"] = self.threshold
        else:
            kwargs["threshold"] = self.threshold
        return fn(outputs, inputs.input_ids, **kwargs)[0]

    def _find_one(self, image: np.ndarray, queries: list[str]) -> dict[str, list[Point]]:
        from PIL import Image

        pil = Image.fromarray(image[:, :, ::-1])
        out: dict[str, list[Point]] = {}
        # One query per call: avoids label mix-ups between similar phrases.
        for q in queries:
            text = q.lower().strip().rstrip(".") + "."
            inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                outputs = self.model(**inputs)
            res = self._post(outputs, inputs, (pil.height, pil.width))
            out[q] = [
                (*box_center(*box), float(score), box[2] - box[0], box[3] - box[1])
                for box, score in zip(res["boxes"].tolist(), res["scores"].tolist())
            ]
        return out
