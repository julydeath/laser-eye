"""SAM 3 via Hugging Face transformers. Runs on a CUDA GPU (Kaggle's free T4/P100).

The official checkpoint is gated: request access at
https://huggingface.co/facebook/sam3 and log in with a Hugging Face token
(on Kaggle, add it as a secret named HF_TOKEN).
"""

from __future__ import annotations

import numpy as np

from ..geometry import Point, box_center
from . import Finder


class Sam3Finder(Finder):
    name = "sam3"

    def __init__(self, checkpoint: str = "facebook/sam3", threshold: float = 0.4, device: str | None = None):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Sam3Processor.from_pretrained(checkpoint)
        self.model = Sam3Model.from_pretrained(checkpoint).to(self.device).eval()
        self.threshold = threshold

    def _find_one(self, image: np.ndarray, queries: list[str]) -> dict[str, list[Point]]:
        from PIL import Image

        pil = Image.fromarray(image[:, :, ::-1])  # BGR -> RGB
        out: dict[str, list[Point]] = {}
        for q in queries:
            inputs = self.processor(images=pil, text=q, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                outputs = self.model(**inputs)
            res = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=self.threshold,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist(),
            )[0]
            pts = []
            for box, score in zip(res["boxes"].tolist(), res["scores"].tolist()):
                cx, cy = box_center(*box)
                pts.append((cx, cy, float(score), box[2] - box[0], box[3] - box[1]))
            out[q] = pts
        return out
